"""Reconstruct matched SB3 starting states, then run independent probe branches."""
import copy
import time
import numpy as np
import pandas as pd
import torch
import panels
import baseline as tr
import act_native as native
import act_kl_native as paired
import act_paper_probe as probes


@torch.no_grad()
def decide(history, base, library, gate, name, held):
    model = tr.MixedActor(history,base.state_dict(),library,gate,False)
    for i, rel in enumerate(history.relatives):
        obs = torch.tensor([[*held,i]],dtype=torch.float32)
        w = model(obs).clamp(*native.bounds(name)).softmax(-1)[0].double().numpy()
        _, held = tr.settle(held,w,np.r_[1.,rel])
    return held


def replay(name, seed, smoke=False):
    market, split, _, base, std, path = panels.inputs(name,seed,panels.input_data(name))
    root = panels.bank_path(name,seed)
    assert panels.digest(root/'bank.pt') == panels.read(root/'ready.json')['bank']
    bank = torch.load(root/'bank.pt',weights_only=True)
    assert bank['base_sha256']==panels.digest(path)
    library = bank['library']
    gate = tr.initial_gate(len(library))
    gate.load_state_dict(bank['gate'])
    context = dict(norm=torch.cat([v.flatten() for v in base.state_dict().values()]).norm().item())
    alarms = [t for t in market.changes if split<t<len(market.dates)-2]
    which = [1] if smoke else ([1,27,52] if name=='COMMODITY_ETF' else
                               np.rint(np.linspace(1,len(alarms)-2,9)).astype(int).tolist())
    start = prev = split
    held = np.eye(1,len(market.names)+1).ravel()
    prior = None
    reference, results = [], []
    for j, alarm in enumerate(alarms[:max(which)+1]):
        held = decide(market.period(start,alarm+2),base,library,gate,name,held)
        history = market.period(prev,alarm+1)

        def fit(engine,method):
            expanded = copy.deepcopy(gate)
            expanded.expand_output(len(library)+1)
            actor = tr.MixedActor(history,base.state_dict(),library,expanded,True)
            return engine.fit_native(history,actor,10000,seed+1+j,std,name,method,prior)

        if j in which:
            period = market.period(alarm+1,alarms[j+1]+2)
            for engine, rows in [(paired,reference),(probes,results)]:
                for method in engine.PAIRS:
                    wall, cpu = time.perf_counter(), time.process_time()
                    logs, snapshots, _ = fit(engine,method)
                    seconds, cpu_s = time.perf_counter()-wall, time.process_time()-cpu
                    for record,(g,vec) in zip(logs,snapshots,strict=True):
                        bp,event,total,n = native.forward(name,market,base,library,context,
                                                          history,period,g,vec,held)
                        rows.append(dict(seed=seed,market=name,stage=j+1,method=method,
                                         seconds=seconds,cpu_s=cpu_s,forward_bp=bp,decision=event,log_bp=total,days=n,**record))
            print('Probe',name,seed,j+1,flush=True)
        if j == max(which):
            break
        # Reconstruct the control trajectory only. No probe affects later starts.
        _, snapshots, prior = fit(native,'reset')
        gate, vector = snapshots[-1]
        with torch.no_grad():
            mass = float(gate(history.signals[:-1]).softmax(-1)[:,-1].mean())
        native.update_library(market,name,alarm,base,library,gate,vector,mass,context)
        prev, start = alarm, alarm+1
    ref = pd.DataFrame(reference)
    probe = pd.DataFrame(results)
    ix = ['method','stage','steps']
    cols = ['vloss','adv_var','alpha','kl','clip','end_kl']
    check = ref.set_index(ix)
    trial = probe.set_index(ix).loc[check.index]
    err = (trial[cols]-check[cols]).abs().max(axis=1)
    assert err.max()<1e-7 and (trial.forward_bp-check.forward_bp).abs().max()<1e-6
    probe['archived_error'] = err.reindex(probe.set_index(ix).index).values
    return ref,probe
