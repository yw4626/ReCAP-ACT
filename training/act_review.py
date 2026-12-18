"""Continuous frozen-policy backtest and common-target evaluation."""
from act_kl_run import PairedRunner, PairAgent
from act_ppo import discount
import numpy as np
import pandas as pd
import torch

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
            rel[:,1:]=torch.as_tensor(self.m.relatives[t:stop],device=self.dev)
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
        self.deploy(self.cuts[s],self.cuts[s+1] if s+1<len(self.cuts) else self.stop)
        return super().advance(obs,day)
