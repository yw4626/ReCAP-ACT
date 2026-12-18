"""Batched ReCAP PPO. Independent parameter/optimizer rows, common noise within seed."""
import math
import torch
from torch import nn
import numpy as np

METHODS=['reset','full','hidden','fixed','inverse','adaptive']
GAMMA=.99
TAU=.95
def linear(x,w,b):
    return x.bmm(w)+b[:,None]
def compress(a):
    return torch.cat([v.flatten(1) for v in a],1)
def split(a,shapes):
    return [v.reshape(len(a),*s) for v,s in zip(a.split([math.prod(s) for s in shapes],dim=1),shapes)]
def params(net,dev):
    return [v.detach().to(dev).T.contiguous() if v.ndim==2 else v.detach().to(dev) for v in net.parameters()]
def mix_weight(eo,ef,kind,mask):
    m=mask.to(eo.dtype)
    count=m.sum().clamp_min(1)
    a,b,c=[(x*m).sum(1)/count for x in (eo.square(),ef.square(),eo*ef)]
    cross=((eo-ef).square()*m).sum(1)/count
    inv=torch.where(a+b>1e-12,b/(a+b).clamp_min(1e-12),.5)
    opt=torch.where(cross>1e-12,((b-c)/cross.clamp_min(1e-12)).clamp(0,1),.5)
    return torch.where(kind==5,opt,torch.where(kind==4,inv,.5)),a,b,c
def discount(r,terminal,gamma):
    acc=torch.zeros_like(r[:,0])
    out=[]
    for i in reversed(range(r.shape[1])):
        acc=r[:,i]+gamma*acc*(~terminal[i])
        out.append(acc)
    return torch.stack(out[::-1],1)
def advantage(r,v,last,done):
    err=r+GAMMA*torch.cat([v[:,1:],last[:,None]],1)*(~done)-v
    return err,discount(err,done,GAMMA*TAU)

class Agent:
    def __init__(self,S,A,F,G,K,D,dev='cuda',dow=False):
        self.S,self.B,self.A,self.F,self.K,self.D,self.dev=S,S*6,A,F,K,D,dev
        self.kind=torch.arange(self.B,device=dev)%6
        self.low,self.high=(0.,1.) if dow else (-10.,10.)
        self.ash=[(G,64),(64,),(64,64),(64,),(64,K+1),(K+1,),(A+F,64),(64,),(64,64),(64,),(64,A),(A,),(A,)]
        self.vsh=[(F+A,64),(64,),(64,64),(64,),(64,1),(1,)]
        self.psh=[(A,64),(64,64),(64,),(64,A),(A,)]
        self.P=sum(map(math.prod,self.psh))
        self.act=self.new(sum(map(math.prod,self.ash)))
        self.val=self.new(2*sum(map(math.prod,self.vsh)))
        self.alpha=self.new(1)
        self.signal=torch.zeros(D,G,device=dev)
        self.features=torch.zeros(D,F,device=dev)
        self.rel=torch.ones(D,A,device=dev)
        self.mask=self.new(K+1)
        self.bank=self.new(K+1,self.P)
        self.pr=self.new(D,K+1,64)
        self.M=torch.zeros_like(self.act); self.Q=torch.zeros_like(self.act)
        self.mv=torch.zeros_like(self.val);self.qv=torch.zeros_like(self.val)
        self.n=torch.zeros((),device=dev)
        self.a=self.act.requires_grad_()
        self.v=self.val.requires_grad_()
        self.cash=self.new(1,A)
        self.cash[:,:,0]=1.
        self.ix=torch.arange(self.B,device=dev)[:,None]
        self.tensors=[self.a,self.v,self.M,self.Q,self.mv,self.qv,self.n,self.alpha]
    def new(self,*shape):
        return torch.zeros(self.B,*shape,device=self.dev)
    @torch.no_grad()
    def restore(self,ck):
        for v,w in zip(self.tensors,ck):v.copy_(w)
    def backup(self):
        return [a.detach().clone() for a in self.tensors]
    def gate(self,par):
        x=self.signal@par[0]+par[1][:,None]
        y=linear(x.relu(),par[2],par[3]).relu()
        z=linear(y,par[4],par[5])
        return (z+self.mask[:,None]).softmax(2)
    def materials(self):
        # Column zero stores the unweighted base. The new gate row is always last.
        w=self.gate(split(self.a,self.ash))
        beta=w[:,:,-1:]
        g0,g1,g2,g3,g4,g5,W,b,L,c,U,e,sd=split(self.a,self.ash)
        coef=torch.cat([torch.ones_like(beta),w[:,:,:-1]],2)
        p=coef.bmm(self.bank)
        d=compress([W[:,:self.A],L,c,U,e])
        p=p+beta*d[:,None]
        h=(coef.unsqueeze(2)@self.pr).squeeze(2)+beta*(self.features@W[:,self.A:]+b[:,None])
        pieces=split(p.flatten(0,1),self.psh)
        return [k.reshape(self.B,self.D,*sh) for sh,k in zip(self.psh,pieces)]+[h,sd]
    def actor(self,material,hold,idx=None):
        w,l,c,u,e,h,sd=material
        if idx is not None:
            w,l,c,u,e,h=[x[:,idx] for x in (w,l,c,u,e,h)]
        # hold = B x days x draws x assets
        x=(hold@w+h.unsqueeze(2)).tanh()
        y=(x@l+c.unsqueeze(2)).tanh()
        return y@u+e.unsqueeze(2)
    def critics(self,hold,day,par=None):
        # The two candidates have separate parameters, the features are shared.
        par=self.v if par is None else par
        B=self.B
        x=hold.repeat_interleave(2,0)
        w,b,v,c,u,e=split(par.reshape(B*2,-1),self.vsh)
        h=self.features@w[:,self.A:]+b[:,None]
        hidden=x.bmm(w[:,:self.A])
        if day is None:
            x=(hidden.view(B*2,self.D,-1,64)+h.unsqueeze(2)).tanh().flatten(1,2)
        else:
            x=(hidden+h[:,day]).tanh()
        z=linear(linear(x,v,c).tanh(),u,e)
        return z.reshape(B,2,-1)
    def pred(self,hold,day):
        y=self.critics(hold,day)
        return self.alpha*y[:,0]+(1-self.alpha)*y[:,1]
    @torch.no_grad()
    def path(self,days,done,hold,noise):
        mat=self.materials()
        sd=mat[-1].exp()[:,None]
        obs=[]; acts=[]; rewards=[]
        for i in range(len(days)):
            obs.append(hold)
            a=self.actor(mat,hold.unsqueeze(2),days[i]).squeeze(2)+noise[i]*sd
            w=a.clamp(self.low,self.high).softmax(-1)
            turn=(w[:,:,1:]-hold[:,:,1:]).abs().sum(-1)
            gross=w*self.rel[days[i]]
            tot=gross.sum(-1)
            rewards.append((tot*(1-.001*turn)).log())
            hold=torch.where(done[i,:,None],self.cash,gross/tot[:,:,None])
            acts.append(a)
        return torch.stack(obs,1),torch.stack(acts,1),torch.stack(rewards,1),hold
    @torch.no_grad()
    def data(self,initial,day,done,noise):
        obs,acts,r,last=self.path(day,done,initial,noise)
        return obs.flatten(1,2),acts.flatten(1,2),r,last
    @torch.no_grad()
    def labels(self,obs,acts,r,last,day,done,lastday,noise):
        vs=self.pred(obs,day.flatten()).view_as(r)
        td,adv=advantage(r,vs,self.pred(last,lastday),done)
        sd=split(self.a,self.ash)[-1]
        lp=-.5*noise.transpose(0,1).flatten(1,2).square().sum(-1)-sd.sum(1)[:,None]
        return adv.flatten(1),(vs+adv).flatten(1),lp,td.square().mean((1,2)),adv.var((1,2),unbiased=False)
    @staticmethod
    def adam(p,g,m,q,n):
        if p.is_cuda and isinstance(n,torch.Tensor):
            torch._fused_adam_([p],[g],[m],[q],[],[n],lr=1e-4,beta1=.9,beta2=.999,weight_decay=0.,eps=1e-5,amsgrad=False,maximize=False)
            return
        m.lerp_(g,.1); q.mul_(.999).addcmul_(g,g,value=.001)
        p.sub_(1.e-4/(1-.9**n)*m/((q/(1-.999**n)).sqrt()+1.e-5))
    def minibatch(self,obs,act,adv,ret,lp,ids,valid):
        # ids groups a stratified mini-batch by date, zero-padding empty cells.
        with torch.enable_grad():
            mat=self.materials()
            sd=mat[-1]
            mu=self.actor(mat,obs[:,ids])
            idx=ids.flatten()
            dlog=-.5*((act[:,ids]-mu)*(-sd[:,None,None]).exp()).square().sum(-1).flatten(1)-sd.sum(-1)[:,None]-lp[:,idx]
            ratio=dlog.exp()
            m=valid.flatten().float()
            n=250
            a=adv[:,idx]
            a=a-(a*m).sum(1,keepdim=True)/n
            a=a/(((a*a*m).sum(1,keepdim=True)/(n-1)).sqrt()+1e-8)
            pi=-(torch.minimum(a*ratio,a*ratio.clamp(.8,1.2))*m).sum(1)/n-.01*sd.sum(-1)
            v=self.pred(obs[:,idx],None)
            vl=((v-ret[:,idx]).square()*m).sum(1)/n
            ga,gv=torch.autograd.grad((pi+.3695*vl).sum(),(self.a,self.v))
        with torch.no_grad():
            kl=((ratio-1-dlog)*m).sum(1)/n
            cf=(((ratio-1).abs()>.2)*m).sum(1)/n
            g2=ga.square().sum(1)
            norm=(g2+gv.square().sum(1)).sqrt()
            scale=(.5/(norm+1e-6)).clamp_max(1)[:,None]
            self.n.add_(1)
            self.adam(self.a,ga*scale,self.M,self.Q,self.n)
            self.adam(self.v,gv*scale,self.mv,self.qv,self.n)
            return torch.stack([kl,cf,g2,norm,vl],1),ga
    def fit_mc(self,par,obs,day,targets,mask,iters=10):
        p=par.detach().clone().requires_grad_()
        m=torch.zeros_like(p);q=torch.zeros_like(p)
        for k in range(iters):
            with torch.enable_grad():
                loss=((self.critics(obs,day,p)-targets[:,None])**2*mask).sum()/mask.sum().clamp_min(1)
                g,=torch.autograd.grad(loss,p)
            with torch.no_grad():
                scale=(.5/(g.view(self.B,2,-1).norm(dim=2,keepdim=True)+1e-6)).clamp_max(1)
                g=(g.view(self.B,2,-1)*scale).view_as(g)
                self.adam(p,g,m,q,k+1)
        return p.detach()
    @torch.no_grad()
    def pilot(self,obs,r,day,done):
        y=discount(r,done,.99).flatten(1)
        valid=(done.flip(0).int().cumsum(0).flip(0)>0)
        train=(torch.arange(25,device=self.dev)<15)[None,:]
        fit=(valid&train).flatten()
        cal=(valid&~train).flatten()
        p=self.fit_mc(self.v,obs,day.flatten(),y,fit)
        errs=self.critics(obs,day.flatten(),p)-y[:,None]
        alpha,mo,mf,c=mix_weight(errs[:,0],errs[:,1],self.kind,cal)
        self.alpha.copy_(torch.where(self.kind[:,None]>=3,alpha[:,None],self.alpha))
        self.v.copy_(torch.where((self.kind>=3)[:,None],p,self.v))
        return torch.stack([alpha,mo,mf,c,cal.sum().expand_as(mo),fit.sum().expand_as(mo)],1)
    @torch.no_grad()
    def distill(self,obs,day):
        approx=self.pred(obs,day)
        selected=(self.alpha<.5).long()
        init=self.v.view(self.B,2,-1)[self.ix,selected].expand(-1,2,-1).reshape(self.B,-1)
        par=self.fit_mc(init,obs,day,approx,torch.ones_like(day,dtype=torch.float32))
        vals=self.critics(obs,day,par)[:,0]
        before=(self.critics(obs,day,init)[:,0]-approx).square().mean(1)
        after=(vals-approx).square().mean(1)
        keep=(self.kind>=3)&(after<before)
        return torch.where(keep[:,None],par.chunk(2,1)[0],init.chunk(2,1)[0]),torch.where(keep,after,before)
    @torch.no_grad()
    def evaluate(self,day,done,noise):
        obs,_,r,_=self.path(day,done,self.cash.expand(-1,day.shape[1],-1),noise)
        y=discount(r,done,.99)
        v=self.pred(obs.flatten(1,2),day.flatten()).view_as(y)
        td,adv=advantage(r,v,torch.zeros_like(v[:,0]),done)
        mean=lambda x:x.mean((1,2))
        return torch.stack([mean((v-y)**2),mean(td**2),adv.var((1,2),unbiased=False),mean(r),mean(y*y),mean(v-y),mean((y-y.mean(2,keepdim=True))**2)],1)
