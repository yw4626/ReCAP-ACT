"""M6/M7 paired agent. Penalty applies only to actor and exploration scale."""
from act_ppo import Agent,split,torch,math

TARGET=.008
def normal_kl(mu0,sd0,mu,sd):
    """KL(old||new), summing coordinates, sd arguments are log standard deviations."""
    diff=sd0-sd
    return (.5*(torch.expm1(2*diff)-2*diff+((mu0-mu)*torch.exp(-sd)).square())).sum(-1)

def penalty(kl):
    return (kl-TARGET).relu().square()/(2*TARGET)

class PairAgent(Agent):
    def __init__(self,S,A,F,G,K,D,dev='cuda',dow=False):
        self.S,self.B,self.A,self.F,self.K,self.D,self.dev=S,S*2,A,F,K,D,dev
        self.kind=torch.full((self.B,),5,device=dev)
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
        self.active=self.new()
        self.oldmu=self.new(2000,self.A)
        self.oldsd=self.new(self.A)

    @torch.no_grad()
    def distributions(self,obs,index,location):
        mats=self.materials()
        mu=self.actor(mats,obs[:,index]).flatten(1,2)
        return mu[:,location],mats[-1]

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
            exact=(normal_kl(self.oldmu[:,ids],self.oldsd[:,None,None],mu,sd[:,None,None]).flatten(1)*m).sum(1)/n
            pi=pi+self.active*penalty(exact)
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
            return torch.stack([kl,cf,g2,norm,vl,exact,(exact>TARGET).float(),self.active*penalty(exact)],1),ga
