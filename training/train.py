"""Build a new experiment from prepared inputs. No archived evaluation CSV is read."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import gc
import json
import time

import torch
import stable_baselines3
import gymnasium
import numpy as np
import pandas as pd

import panels
from act_run import Runner
from act_kl_run import PairedRunner
from act_paper_ablate import FreshRunner
from act_paper_prior import PriorRunner
from act_review import Audit
from controls import replay
from accounts import daily

ARMS = {
    'all_steps': (Runner, {}),
    'paired_steps': (PairedRunner, {}),
    'supplement': (FreshRunner, {'adaptive':'reset_kl', 'adaptive_kl':'pilot_kl'}),
    'prior': (PriorRunner, {'adaptive':'inverse_kl', 'adaptive_kl':'oldpilot_kl'}),
}
PARTS = ['prepare', *ARMS, 'accounts', 'probes', 'collect']


def save(df, path):
    tmp = path.with_suffix('.partial')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def replay_batch(name, seeds, device, arm, smoke):
    klass, names = ARMS[arm]
    task = klass(name,seeds,device)
    task.check()
    frames = []
    count = 2 if smoke else len(task.cuts)-1
    for j in range(count):
        tic = time.monotonic()
        frame = task.train(j)
        frame['seconds'] = time.monotonic()-tic
        frame.method = frame.method.replace(names)
        assert frame.mc_mse.gt(0).all()
        assert np.isfinite(frame.select_dtypes('number')).all().all()
        frames.append(frame)
        print(name, arm, j+1, '/', count, flush=True)
    data = pd.concat(frames,ignore_index=True)
    assert len(data)==count*len(seeds)*5*(6 if arm=='all_steps' else 2)
    if arm in ('paired_steps','all_steps'):
        data.loc[data.stage==count,data.columns.str.startswith('next_')] = np.nan
        if arm=='paired_steps':
            data = data[data.stage>1]
            assert data.loc[data.method=='adaptive','penalty'].eq(0).all()
    return data


def replay_arm(name,seeds,device,arm,folder,smoke):
    # The historical six-arm NAS100 run used two batches of five seeds.
    batches = [seeds[:5],seeds[5:]] if name=='NAS100' and arm=='all_steps' and len(seeds)>5 else [seeds]
    records = []
    for batch in batches:
        records.append(replay_batch(name,batch,device,arm,smoke))
        gc.collect()
        torch.cuda.empty_cache()
    save(pd.concat(records,ignore_index=True),folder/(arm+'.csv'))


def trade(name,seeds,device,folder,smoke,reset):
    task = Audit(name,seeds,device)
    task.orth,task.reset = False,reset
    task.common,task.daily,task.origin,task.relatives = [],[],[],[]
    task.stop = len(task.m.dates)-1
    if smoke:
        task.stop = task.cuts[3]
        task.cuts = task.cuts[:3]
    task.check()
    task.deploy(task.cuts[0],task.cuts[1],True)
    for j in range(len(task.cuts)-1):
        task.train(j,limit=5)
    if not reset:
        save(pd.concat(task.common,ignore_index=True),folder/'same_target.csv')
    raw = torch.stack(task.daily).cpu().numpy()
    methods = ['reset'] if reset else ['adaptive','adaptive_kl']
    dates = task.m.dates[task.cuts[0]:task.stop+1].astype(str)
    assert len(dates)==len(raw)+1
    path = folder/('reset.npz' if reset else 'pair.npz')
    np.savez_compressed(path,dates=dates,source_stage=task.origin,cuts=task.cuts,
                        data=raw[:,::2] if reset else raw,methods=methods,
                        rel=torch.stack(task.relatives).cpu().numpy(),
                        assets=['cash',*task.m.names],seeds=seeds)
    return daily(path,name,seeds)


def run_probes(name,seeds,folder,smoke):
    selected = seeds if name=='COMMODITY_ETF' or smoke else [0]
    records = []
    for seed in selected:
        path = folder/f'probe_{seed}.csv'
        ref = folder/f'native_{seed}.csv'
        if not (ref.exists() and path.exists()):
            base,probes = replay(name,seed,smoke)
            save(base,ref)
            save(probes,path)
        records.append((pd.read_csv(ref),pd.read_csv(path)))
    for filename,frames in zip(['native_all','probes'],zip(*records)):
        save(pd.concat(frames,ignore_index=True),folder/(filename+'.csv'))


def run(name,seeds,device,smoke,parts):
    folder = panels.WORK/name
    folder.mkdir(exist_ok=True,parents=True)
    if 'prepare' in parts:
        for seed in seeds:
            panels.prepare(name,seed,smoke)
    if not set(parts)-{'prepare','collect'}:
        return
    # Use an isolated non-default stream for the captured PPO minibatch graphs.
    scope = torch.cuda.stream(torch.cuda.Stream()) if device=='cuda' else nullcontext()
    with scope:
        for arm in ARMS:
            if arm in parts and not (folder/(arm+'.csv')).exists():
                replay_arm(name,seeds,device,arm,folder,smoke)
                gc.collect()
                torch.cuda.empty_cache()
        if 'accounts' in parts and not (folder/'accounts.csv').exists():
            frames = [trade(name,seeds,device,folder,smoke,reset) for reset in (True,False)]
            save(pd.concat(frames,ignore_index=True),folder/'accounts.csv')
            gc.collect()
    if 'probes' in parts and not (folder/'probes.csv').exists():
        run_probes(name,seeds,folder,smoke)


def collect(markets):
    data = panels.WORK/'data'
    data.mkdir(exist_ok=True)
    for stem in [*ARMS,'same_target','accounts','native_all','probes']:
        paths = [panels.WORK/m/(stem+'.csv') for m in markets]
        if not all(p.exists() for p in paths):
            raise FileNotFoundError(next(p for p in paths if not p.exists()))
        frame = pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
        assert set(frame.market)==set(markets)
        save(frame,data/(stem+'.csv'))
        print(stem,len(frame))


def main():
    if not __debug__:
        raise RuntimeError('Remove -O to enable validation checks.')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true',help='Two offline fits, two online regimes and one probe start per market')
    cli.add_argument('--market',nargs='+',choices=list(panels.BUDGET))
    cli.add_argument('--seeds',type=int,choices=range(1,11))
    cli.add_argument('--part',nargs='+',choices=PARTS,default=PARTS)
    cli.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    cli.add_argument('--run',default=None,help='Simple name under results/')
    opt = cli.parse_args()
    name = opt.run or ('smoke' if opt.smoke else 'full')
    if not name.replace('_','').replace('-','').isalnum():
        cli.error('Use letters, digits, - and _ in the run name')
    if opt.device=='cuda' and not torch.cuda.is_available():
        cli.error('CUDA unavailable. Use --device cpu.')
    markets = opt.market or (['COMMODITY_ETF'] if opt.smoke else list(panels.BUDGET))
    seeds = list(range(opt.seeds or (1 if opt.smoke else 10)))
    panels.WORK = panels.PROJECT/'results'/name
    panels.WORK.mkdir(exist_ok=True,parents=True)
    meta = panels.WORK/'config.json'
    config = dict(seeds=seeds,smoke=opt.smoke,device=opt.device,torch=str(torch.__version__),
                  sb3=stable_baselines3.__version__,gym=gymnasium.__version__,numpy=np.__version__,pandas=pd.__version__,
                  code={f.name:panels.digest(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
                  inputs=panels.digest(panels.PANELS/'SHA256SUMS'))
    if meta.exists() and panels.read(meta)!=config:
        cli.error('Incompatible run configuration. Choose a new --run name.')
    meta.write_text(json.dumps(config,indent=2))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for market in markets:
        run(market,seeds,opt.device,opt.smoke,opt.part)
    if 'collect' in opt.part:
        collect(markets)
    print('Finished',panels.WORK)


if __name__=='__main__':
    main()
