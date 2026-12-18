"""Recompute fees, holdings, drawdown and returns from recorded target weights."""
import numpy as np
import pandas as pd


def daily(path,name,seeds):
    with np.load(path,allow_pickle=False) as f:
        Z = {k:f[k] for k in f.files}
    dates=Z['dates']
    assert (dates[1:] > dates[:-1]).all()
    n=np.searchsorted(dates,'2025-04-29',side='right')-1
    a=Z['data'][:n].astype('float64')
    cuts=Z['cuts']
    origin=Z['source_stage'][:n]
    np.testing.assert_array_equal(np.searchsorted(cuts[1:]-cuts[0],np.arange(n),side='right'),origin)
    w=a[:,:,3:]
    np.testing.assert_allclose(w.sum(2),1,atol=2e-6)
    assert (w>=0).all()
    gross=w*Z['rel'][:n,None,:]
    factors=gross.sum(axis=-1)
    held=np.zeros_like(w);held[0,:,0]=1
    held[1:]=gross[:-1]/factors[:-1,:,None]
    turn=np.abs(w[:,:,1:]-held[:,:,1:]).sum(axis=2)
    net=factors*(1-.001*turn)
    for observed,reconstructed in zip(a.transpose(2,0,1)[:3],[factors,turn,net]):
        np.testing.assert_allclose(observed,reconstructed,atol=1.5e-6)
    # Accumulate float64 returns reconstructed directly from the recorded allocations.
    nav=np.vstack([np.ones(net.shape[1]),np.cumprod(net,axis=0)])
    r=net-1
    mdd=(1-nav/np.maximum.accumulate(nav,axis=0)).max(axis=0)
    methods=Z['methods']
    res=pd.DataFrame(dict(market=name,method=np.tile(methods,len(seeds)),seed=np.repeat(seeds,len(methods)),
        first=dates[0],last=dates[n],days=n,CR=100*(nav[-1]-1),SR=np.sqrt(252)*r.mean(0)/r.std(0),
        MDD=100*mdd,gross_CR=100*(factors.prod(0)-1),fee_log_bp=-1e4*np.log1p(-.001*turn).mean(0),turnover_pct=100*turn.mean(0),fee_bp=10*turn.mean(0),daily_log_bp=10000*np.log(net).mean(0)))
    return res
