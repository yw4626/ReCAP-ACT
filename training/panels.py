"""Load frozen research tensors, and train base actors and offline banks."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import baseline as tr

PROJECT = Path(__file__).resolve().parents[1]
PANELS = PROJECT / 'inputs'
BUDGET = dict(COMMODITY_ETF=100000, DOW30=100000, NIKKEI30=100000, NAS100=2000000)
WORK = PROJECT / 'results' / 'full'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def store(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    tmp.replace(path)


def input_data(name):
    if name not in BUDGET:
        raise ValueError(name)
    path = PANELS / (name + '.npz')
    hashes = {line.split()[1]: line.split()[0] for line in
              (PANELS / 'SHA256SUMS').read_text().splitlines()}
    if digest(path) != hashes[path.name]:
        raise ValueError(f'Input checksum mismatch: {name}')
    with np.load(path, allow_pickle=False) as f:
        m = tr.Market(f['dates'], f['assets'].tolist(), torch.from_numpy(f['features']),
                      torch.from_numpy(f['signals']), f['change_points'].tolist(), f['relatives'])
    n, a = len(m.dates), len(m.names)
    assert m.features.shape == (n, 26*a) and m.signals.shape == (n, 6)
    assert m.relatives.shape == (n-1, a) and (m.relatives > 0).all()
    assert np.isfinite(m.relatives).all() and torch.isfinite(m.features).all() and torch.isfinite(m.signals).all()
    assert np.all(m.dates[1:] > m.dates[:-1]) and m.changes == sorted(set(m.changes))
    split = int(m.dates.searchsorted(np.datetime64('2020-05-01')))
    end = int(m.dates.searchsorted(np.datetime64('2025-04-29'), side='right'))
    return m, split, end


def bank_path(name, seed):
    return WORK / 'offline' / name / f's{seed}'


def inputs(name, seed, prepared):
    m, split, end = prepared
    path = bank_path(name, seed) / 'base.pt'
    state = torch.load(path, weights_only=True, map_location='cpu')
    assert state['seed'] == seed and state['train_last'] == str(m.dates[split-1])
    a = len(m.names) + 1
    actor = tr.network(m.features.shape[1]+a, a)
    actor.load_state_dict(state['weights'])
    return m, split, end, actor.eval(), state['log_std'], path


def prepare(name, seed, smoke=False, base_only=False):
    torch.set_num_threads(1)
    m, split, end = prepared = input_data(name)
    folder = bank_path(name, seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'base.pt'
    steps = 2000 if smoke else BUDGET[name]
    spec = dict(seed=seed, steps=steps, train_last=str(m.dates[split-1]),
                panel=digest(PANELS / (name+'.npz')), engine=digest(Path(tr.__file__)),
                builder=digest(Path(__file__)), torch_version=str(torch.__version__))
    if not path.exists():
        actor, std, count = tr.fit_base(m.period(0,split), seed, steps, name)
        assert count == steps
        store(path, dict(**spec, weights=actor.state_dict(), log_std=std))
    state = torch.load(path, weights_only=True)
    if any(state[k] != v for k,v in spec.items()):
        raise ValueError(f'Incompatible run in {folder}. Choose a new output directory.')
    if base_only:
        print('Base trained', name, seed, flush=True)
        return
    ready = folder / 'ready.json'
    if ready.exists():
        record = read(ready)
        assert digest(path) == record['base'] and digest(folder/'bank.pt') == record['bank']
        return
    _, _, _, actor, std, _ = inputs(name, seed, prepared)
    stages = tr.training_stages(m.changes, split)
    if smoke:
        stages = stages[-2:]
    tr.set_seed(seed)
    base = actor.state_dict()
    norm = torch.cat([p.flatten() for p in base.values()]).norm().item()
    lib = []
    progress = folder / 'progress.pt'
    start = 0
    if progress.exists():
        ck = torch.load(progress, weights_only=True)
        assert ck['base'] == digest(path)
        start, lib = ck['next'], ck['library']
        torch.set_rng_state(ck['rng'])
    for i in range(start, len(stages)):
        lo, hi = stages[i]
        history = m.period(lo, hi+1)
        net = copy.deepcopy(actor)
        tr.ppo_fit(history, tr.IndexedNet(history,net), 2000 if smoke else 10000,
                   seed, std, unit=name=='DOW30')
        delta = {k: v-base[k] for k,v in net.state_dict().items()}
        tr.insert(lib, delta, 1e-4, norm)
        if (i+1)%10 == 0:
            store(progress,dict(base=digest(path),next=i+1,library=lib,rng=torch.get_rng_state()))
            print('Offline',name,seed,i+1,len(stages),flush=True)
    gate = tr.initial_gate(len(lib))
    store(folder/'bank.pt',dict(library=lib,gate=gate.state_dict(),base_sha256=digest(path),
                                assets=m.names,first_action=str(m.dates[split])))
    tmp = folder/'ready.tmp'
    tmp.write_text(json.dumps(dict(base=digest(path),bank=digest(folder/'bank.pt'))))
    tmp.replace(ready)
    progress.unlink(missing_ok=True)
    print('Bank ready',name,seed,len(lib),flush=True)
