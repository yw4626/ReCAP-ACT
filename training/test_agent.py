"""Independent tests of both the objective and the input/index alignment."""
import numpy as np
import torch
from act_kl_agent import PairAgent, TARGET, normal_kl
from act_ppo import mix_weight
def schedule(L,offset,n=80):
    dd=(np.arange(n)[:,None]+np.arange(25)*L//25+offset)%L
    return dd,dd==L-1,(dd[-1]+1)%L

def groups(day,D,rng,epochs=10):
    # Randomize within each date and interleave across mini-batches.
    B=day.size//250
    counts=np.bincount(day.ravel(),minlength=D)
    cap=int(np.ceil(counts.max()/B))
    ids=np.empty((epochs,B,250),dtype=np.int64)
    a=day.ravel()
    for i in range(epochs):
        order=np.argsort(rng.random(a.size)+a)
        ids[i]=order.reshape(250,B).T
    ids=ids.reshape(-1,250)
    ix=a[ids]
    rank=np.arange(250)[None,:]
    first=np.where(np.diff(ix,axis=1,prepend=-1)!=0,rank,0)
    dst=ix*cap+rank-np.maximum.accumulate(first,axis=1)
    z=np.full((len(ids),D*cap),-1,dtype=np.int64)
    np.put_along_axis(z,dst,ids,axis=1)
    return z.reshape(-1,D,cap)

def packed(days,D,device):
    # Build a dense table by day and a map back to rollout order.
    d=days.flatten()
    width=np.bincount(d).max()
    order=np.argsort(d,kind='stable')
    offset=np.arange(len(d))-np.searchsorted(d[order],d[order])
    idx=np.zeros((D,width),dtype=np.int64)
    idx[d[order],offset]=order
    loc=np.empty(len(d),dtype=np.int64)
    loc[order]=d[order]*width+offset
    return torch.as_tensor(idx,device=device),torch.as_tensor(loc,device=device)


from act_kl_agent import penalty
from torch.distributions import Independent,Normal,kl_divergence
def run(device):
    torch.manual_seed(66)
    # Calibration optimum, two endpoints, and the identical-error fallback.
    old=torch.tensor([[1.,0.],[1.,2.],[2.,4.],[1.,1.]],device=device)
    fresh=torch.tensor([[0.,1.],[2.,4.],[1.,2.],[1.,1.]],device=device)
    alpha,*_=mix_weight(old,fresh,torch.full((4,),5,device=device),torch.ones(2,device=device))
    torch.testing.assert_close(alpha,torch.tensor([.5,1.,0.,.5],device=device))
    for A in [6,31,101]:
        m0,m1=torch.randn((2,7,15,A),dtype=torch.float64,device=device)
        s0,s1=torch.randn((2,7,1,A),dtype=torch.float64,device=device)
        m1.requires_grad_();s1.requires_grad_()
        d=normal_kl(m0,s0,m1,s1)
        ref=kl_divergence(Independent(Normal(m0,s0.exp()),1),Independent(Normal(m1,s1.exp()),1))
        torch.testing.assert_close(d,ref)
        torch.testing.assert_close(torch.autograd.grad(d.sum(),(m1,s1)),torch.autograd.grad(ref.sum(),(m1,s1)))
    z=torch.tensor([0.,TARGET/2,TARGET,2*TARGET],device=device,requires_grad=True)
    torch.testing.assert_close(torch.autograd.grad(penalty(z).sum(),z)[0],torch.tensor([0.,0.,0.,1.],device=device))
    for L in range(11,57):
        D=24 if L<=24 else 36 if L<=36 else 56
        for length in (40,80):
            day,_,_=schedule(L,80,length)
            idx,loc=packed(day,D,device)
            torch.testing.assert_close(idx.flatten()[loc],torch.arange(length*25,device=device))
            torch.testing.assert_close(loc//idx.shape[1],torch.as_tensor(day.flatten(),device=device,dtype=torch.long))
    a=PairAgent(1,7,5,4,3,24,device)
    with torch.no_grad():
        for t in (a.features,a.signal,a.v,a.a,a.pr,a.bank):t.normal_(std=.03)
        for t in (a.v,a.a,a.pr,a.bank):t[1].copy_(t[0])
        a.alpha.fill_(.6)
        a.active[1]=1
        obs=a.new(1000,7).normal_()
        obs[1].copy_(obs[0])
        days=schedule(23,0,40)[0]
        idx,loc=packed(days,24,device)
        mu,sd=a.distributions(obs,idx,loc)
        target=a.actor(a.materials(),obs.unsqueeze(2),torch.as_tensor(days.flatten(),device=device)).squeeze(2)
        torch.testing.assert_close(mu,target)
        a.oldsd.copy_(sd)
        a.oldmu[:,:1000].copy_(mu+.22)
        ids=torch.as_tensor(groups(days,24,np.random.default_rng(77))[0],device=device)
        lp=-sd.sum(-1)[:,None].expand(-1,1000).clone()
        arg=(obs,mu,a.new(1000),a.new(1000),lp,ids.clamp_min(0),ids>=0)
        save=a.backup()
        st,g=a.minibatch(*arg)
        assert st[0,-1]==0 and st[1,-1]>0 and torch.norm(g[1]-g[0])>0
        a.restore(save)
        a.oldmu[:,:1000].copy_(mu)
        st,g=a.minibatch(*arg)
        assert not st[:,-1].any()
        torch.testing.assert_close(g[1],g[0])
    print(device,'PASS: KL and gradient compared with torch.distributions; hinge, 92 rollout layouts, old-policy alignment and paired actor gradient.')
if __name__=='__main__':
    torch.set_num_threads(1)
    run('cpu')
    if torch.cuda.is_available():run('cuda')

