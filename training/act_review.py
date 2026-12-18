"""Additional review experiments. Run from ReCAP with the original local banks."""
from act_kl_run import PairedRunner, PairAgent, NAMES, OUT, TARGET
from act_ppo import discount
import numpy as np
import pandas as pd
import torch, gc, time, json, hashlib, argparse
from pathlib import Path
DEST=OUT.parent/'act_review_v2'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class AuditAgent(PairAgent):
    @torch.no_grad()
    def pilot(self,obs,r,day,done):
        task=self.task
        if task.reset:
            return self.new(6)
        info=super().pilot(obs,r,day,done)
        if not task.orth:
            L,j=task.L,task.j
            d=torch.arange(L,device=self.dev)[:,None].expand(-1,16)
            q=d==L-1
            h,_,rr,_=self.path(d,q,self.cash.expand(-1,16,-1),task.noise(j,79,L,16))
            y=discount(rr,q,.99).flatten(1)
            eo,ef=(self.critics(h.flatten(1,2),d.flatten())-y[:,None]).unbind(1)
            a,A,B,C=info[:,:4].unbind(1)
            b=torch.where(A+B>1e-12,B/(A+B).clamp_min(1e-12),.5)
            err=lambda x:(x[:,None]*eo+(1-x[:,None])*ef).square().mean(1)
            z=torch.stack([a,A,B,C,b,ef.square().mean(1),eo.square().mean(1),
                           (.5*(eo+ef)).square().mean(1),err(b),err(a),y.square().mean(1)],1)
            frame=pd.DataFrame(z[1::2].cpu().numpy(),columns='alpha A B C inverse_weight fresh carried equal inverse mixed target2'.split())
            task.common.append(frame.assign(seed=task.seeds,stage=j+1,market=task.name,days=L))
        return info
    @torch.no_grad()
    def distill(self,obs,day):
        if self.task.reset:return self.val.chunk(2,1)[0].clone(),self.new()
        return super().distill(obs,day)

class Audit(PairedRunner):
    def getnet(self,L):
        a=super().getnet(L)
        a.__class__=AuditAgent
        a.task=self
        return a
    @torch.no_grad()
    def setup(self,j):
        self.j=j
        n=self.name
        try:
            if self.orth:self.name=n+'_GAIN1'
            a,L=super().setup(j)
        finally:self.name=n
        if self.reset:
            a.active.zero_()
            a.kind.zero_()
            old,fresh=a.val.chunk(2,1)
            old.copy_(fresh)
        return a,L

    @torch.no_grad()
    def deploy(self,start,end,base=False):
        # No evaluation observation or position is fed back to PPO.
        a=self.net
        keep=[a.features,a.signal,a.pr,a.mask]
        back=[v.clone() for v in keep]
        if base:
            a.mask[:,:-1].fill_(-torch.inf) # all gate mass on the initial zero delta
            self.position=a.cash[:,0].clone()
        for t in range(start,end,a.D):
            stop=min(t+a.D,end)
            n=stop-t
            a.features[:n].copy_(self.m.features[t:stop])
            a.signal[:n].copy_(self.m.signals[t:stop])
            f=torch.cat([a.features,torch.ones(a.D,1,device=self.dev)],1)
            a.pr.copy_((f@self.first).transpose(1,2))
            mat=a.materials()
            rel=torch.ones(n,self.A,device=self.dev)
            rel[:,1:]=torch.as_tensor(self.m.prices[t+1:stop+1]/self.m.prices[t:stop],device=self.dev)
            for k in range(n):
                sub=[v[:,k:k+1] for v in mat[:-1]]+[mat[-1]]
                mu=a.actor(sub,self.position[:,None,None,:])[:,0,0,:]
                w=mu.clamp(a.low,a.high).softmax(-1)
                tv=(w[:,1:]-self.position[:,1:]).abs().sum(1)
                g=w*rel[k]
                gross=g.sum(1)
                self.position=g/gross[:,None]
                self.daily.append(torch.cat([gross[:,None],tv[:,None],(gross*(1-.001*tv))[:,None],w],1))
                self.relatives.append(rel[k])
                self.origin.append(0 if base else self.j+1)
        for v,b in zip(keep,back):v.copy_(b)

    @torch.no_grad()
    def advance(self,obs,day):
        s=self.j+1
        self.deploy(self.cuts[s],self.cuts[s+1] if s+1<len(self.cuts) else len(self.m.dates)-1)
        return super().advance(obs,day)

def run(n,reset,orth):
    folder=DEST/('gain1' if orth else 'original')/n/('reset' if reset else 'pair')
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'done.json').exists():return
    begin=time.monotonic()
    task=Audit(n,list(range(10)),'cuda')
    task.orth,task.reset=orth,reset
    task.common=[];task.daily=[];task.origin=[];task.relatives=[]
    cfg=json.loads((OUT/'main'/n/'s0_10'/'setup.json').read_text())
    assert task.cuts==cfg['cuts'] and task.source==cfg['source']
    meta=dict(market=n,reset=reset,orth=orth,source=task.source,cuts=task.cuts,gpu=torch.cuda.get_device_name(),torch=torch.__version__,ref_error=task.check(),
              sha256={k:sha(k) for k in ('act_review.py','act_ppo.py','act_run.py','act_kl_agent.py','act_kl_run.py')})
    task.deploy(task.cuts[0],task.cuts[1],True)
    rows=[]
    for j in range(len(task.cuts)-1):
        z=task.train(j,limit=5)
        if reset:
            z=z[z.method=='adaptive'].copy()
            z['method']='reset'
        rows.append(z)
        if j%5==0 or j==len(task.cuts)-2:
            print(n,folder.parent.parent.name,folder.name,j+1,len(task.cuts)-1,round(time.monotonic()-begin,2),flush=True)
    pd.concat(rows).to_csv(folder/'steps.csv',index=False)
    if task.common:pd.concat(task.common).to_csv(folder/'same_target.csv',index=False)
    raw=torch.stack(task.daily).cpu().numpy()
    rel=torch.stack(task.relatives).cpu().numpy()
    dates=np.array([str(d)[:10] for d in task.m.dates[task.cuts[0]:]])
    assert len(dates)==len(raw)+1 and np.isfinite(raw).all() and (raw[:,:,2]>0).all()
    assert np.max(abs(raw[:,:,3:].sum(2)-1))<1.e-5
    np.savez_compressed(folder/'daily.npz',dates=dates,source_stage=task.origin,assets=['cash',*task.m.names],rel=rel,
                        data=raw[:,::2] if reset else raw,methods=['reset'] if reset else ['adaptive','adaptive_kl'],
                        columns=['gross_factor','risky_l1','net_factor','cash',*task.m.names])
    meta.update(seconds=time.monotonic()-begin,dates=[str(dates[0]),str(dates[-1])])
    (folder/'done.json').write_text(json.dumps(meta,indent=2,default=int))
    del task
    gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in NAMES:
            for reset in [False,True]:run(n,reset,False)
        for reset in [False,True]:run('NIKKEI30',reset,True)

