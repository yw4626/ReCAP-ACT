"""Matched metrics and seed-block inference used for ReCAP-ACT."""
import itertools
import pandas as pd
import numpy as np

MARKETS=['COMMODITY_ETF','DOW30','NIKKEI30','NAS100']
NUM=dict(zip(MARKETS,[54,54,49,55]))
D=[1000,2000,5000,10000,20000]
ID=['market','seed','stage']
K=['market','seed','method']
PAIR=['adaptive','adaptive_kl']
METHODS=['reset','full','hidden','fixed','inverse',*PAIR]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
BOOT=np.random.default_rng(351840).integers(0,10,(20000,10))
SIGNS=np.array(list(itertools.product([-1.,1.],repeat=10)))
def metrics(z,target):
    key=ID+['method']
    q=z.pivot(index=key,columns='steps',values='mc_mse')[D]
    assert not q.isna().any().any()
    won=q.le(target.reindex(q.index.droplevel(-1)).to_numpy(),axis=0)
    assert len(q)>0 and q.index.droplevel(-1).isin(target.index).all()
    hits=pd.DataFrame(dict(by5=won[D[:3]].any(axis=1),exact5=won[5000],miss=~won.any(axis=1),
                            cap=won.idxmax(axis=1).where(won.any(axis=1),20000)),index=q.index)
    out=hits.groupby(level=K).mean()
    for k in ['mc_mse','adv_var','td_mse','grad_var']:
        tab=z.pivot(index=key,columns='steps',values=k)[D]
        y=np.log(tab.to_numpy())
        integral=((y[:,1:]+y[:,:-1])@np.diff(np.log(D)))/(2*np.log(20))
        out[k]=pd.Series(integral,index=q.index).groupby(level=K).mean()
    avg=['kl','clip']+[k for k in ('end_kl','state_max_kl','move','above','batch_exact','penalty') if k in z]
    out=out.join(z.groupby(K)[avg].mean())
    for k in ['kl','grad_var','end_kl']:
        if k in z:
            out[k+'_p95']=z.groupby(K+['steps'])[k].quantile(.95).groupby(level=K).mean()
    for n in D:
        b=z[z.steps==n].groupby(K)
        out['return'+str(n)]=b.reward.mean()*1e4
        out['logerr'+str(n)]=b.mc_mse.apply(lambda s:np.log(s).mean())
    st=z[z.steps==10000].dropna(subset=['next_mc_mse'])
    out['next_return']=st.groupby(K).next_reward.mean()*1e4
    out['next_mc_mse']=st.groupby(K).next_mc_mse.apply(lambda s:np.log(s).mean())
    assert np.isfinite(out.values).all()
    return out
def islog(k):
    return k in ['mc_mse','adv_var','td_mse','grad_var','next_mc_mse'] or k.startswith('logerr')
def summary(t):
    g=t.groupby(level='method').mean()
    g['log_sd']=t.groupby(level=['method','seed']).mc_mse.mean().groupby(level='method').std()
    for k in g:
        if islog(k):g[k]=np.exp(g[k])
    return g
def effect(t,k,control=PAIR[0]):
    v=t[k].unstack('method').groupby(level='seed').mean()
    assert list(v.index)==list(range(10))
    a=v[control].to_numpy();b=v[PAIR[1]].to_numpy()
    if islog(k):
        a0,b0=np.exp(a.mean()),np.exp(b.mean())
        u=b-a
        out=np.exp(u[BOOT].mean(1))
        estimate=np.exp(u.mean());mode='ratio'
    else:
        a0,b0=a.mean(),b.mean()
        u=b-a
        out=u[BOOT].mean(1)
        estimate=u.mean(); mode='difference'
        if k in ['kl','clip','end_kl','kl_p95','grad_var_p95','end_kl_p95','state_max_kl','move','batch_exact','vloss','cpu_s','seconds']:
            out=b[BOOT].mean(1)/a[BOOT].mean(1)
            estimate=b0/a0;mode='ratio'
    lo,hi=np.quantile(out,[.025,.975])
    p=(np.abs(SIGNS@u/10)>=abs(u.mean())-1e-13).mean()
    return dict(metric=k,control=control,base=a0,M7=b0,mode=mode,estimate=estimate,low=lo,high=hi,p=p,lower_seeds=int((u<0).sum()))
def curves(z):
    out=[]
    for n,g in z.groupby('steps'):
        step=g.copy()
        fields=['mc_mse','grad_var','adv_var']
        step[fields]=np.log(step[fields])
        fields+=['kl','clip','end_kl','batch_exact','move','above','state_max_kl']
        q=step.groupby(K)[fields].mean()
        q['reward_bp']=step.groupby(K).reward.mean()*10000
        q['end_kl_p95']=step.groupby(K).end_kl.quantile(.95)
        for k in q:out.append(dict(steps=n,**effect(q,k)))
    return pd.DataFrame(out)

