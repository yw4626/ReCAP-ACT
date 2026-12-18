"""Run on cached local ReCAP formal checkpoints. See act_protocol.md."""
import time,sys,argparse,json,hashlib,os,gc
from pathlib import Path
from act_ppo import *
import pandas as pd
from six_baseline import bank_path,inputs,tr,digest,replay,read
OUT=Path(__file__).parent/'results'/'adaptive_critic_v1'
NAMES=['COMMODITY_ETF','DOW30','NIKKEI30','NAS100']
def tensor_pack(state):
    return [v.T.contiguous() if v.ndim==2 else v for v in state.values()]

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

class Runner:
    def __init__(self,name,seeds,device):
        self.name,self.seeds,self.dev=name,seeds,device
        self.S=len(seeds);self.B=6*self.S
        self.rng=np.random.default_rng(12307)
        self.prep=replay.input_data(name,'formal')
        m,i,_=self.prep
        self.m=m
        self.cuts=[i]+[t for t in tr.change_points(m.raw_signals) if i<t<len(m.dates)-2]
        self.A=len(m.names)+1; self.F=m.features.shape[1]
        self.K=196
        self.net=None
        self.graph=None
        self.previous=None
        self.last=None
        self.source=[]
        self.init()
    @torch.no_grad()
    def init(self):
        A,F,K=self.A,self.F,self.K
        self.std=[];self.gates=[];self.norm=[]
        self.size=torch.zeros(self.B,dtype=torch.long,device=self.dev)
        self.norms=[]
        self.first=torch.zeros(self.B,K+1,F+1,64,device=self.dev)
        self.rest=torch.zeros(self.B,K+1,64*A*2+64*64+64+A,device=self.dev)
        for j,seed in enumerate(self.seeds):
            m,_,_,base,std,path=inputs('formal',self.name,seed,self.prep)
            root=bank_path('formal',self.name,seed)
            key=digest(root/'bank.pt')
            assert key==read(root/'ready.json')['bank']
            x=torch.load(root/'bank.pt',weights_only=True)
            assert x['assets']==m.names and x['base_sha256']==digest(path)
            self.source.append(dict(seed=seed,bank=key,base=x['base_sha256']))
            lib=x['library']
            assert len(lib)+len(self.cuts)-1<=K
            self.size[6*j:6*j+6]=len(lib)
            self.std.append(std)
            self.norm.append(torch.cat([v.flatten() for v in base.state_dict().values()]).norm())
            g=tr.initial_gate(len(lib));g.load_state_dict(x['gate'])
            gate=params(g,'cpu')
            gate[-2]=torch.nn.functional.pad(gate[-2],(0,K+1-len(lib)))
            gate[-1]=torch.nn.functional.pad(gate[-1],(0,K+1-len(lib)))
            self.gates.append(torch.cat([t.flatten() for t in gate]))
            w,b,l,c,u,e=[torch.stack(gp) for gp in zip(*(tensor_pack(state) for state in [base.state_dict(),*lib]))]
            bank=torch.cat([w[:,A:],b[:,None,:]],1).to(self.dev)
            rest=compress([w[:,:A],l,c,u,e]).to(self.dev)
            self.first[6*j:6*j+6,:len(lib)+1]=bank
            self.rest[6*j:6*j+6,:len(lib)+1]=rest
            if not j:
                self.example=base,g,lib
            del w,x,lib,base
        self.std,self.norm,self.gates=[torch.stack(t).to(self.dev).repeat_interleave(6,0) for t in (self.std,self.norm,self.gates)]
    @torch.no_grad()
    def getnet(self,L):
        D=24 if L<=24 else 36 if L<=36 else 56
        if self.net is None or self.net.D!=D:
            self.graph=None
            a=Agent(self.S,self.A,self.F,self.m.signals.shape[1],self.K,D,self.dev,self.name=='DOW30')
            self.net=a
        return self.net
    @torch.no_grad()
    def stage(self,j):
        t0,t1=self.cuts[j:j+2]
        L=t1-t0; a=self.getnet(L)
        a.signal[:L].copy_(self.m.signals[t0:t1])
        a.features[:L].copy_(self.m.features[t0:t1])
        a.rel[:L,1:].copy_(torch.tensor(self.m.prices[t0+1:t1+1]/self.m.prices[t0:t1]))
        return a,L
    @torch.no_grad()
    def setup(self,j):
        a,L=self.stage(j)
        a.bank.copy_(self.rest)
        f=torch.cat([a.features,torch.ones(a.D,1,device=self.dev)],1)
        a.pr.copy_((f@self.first).transpose(1,2))
        a.mask[:,:-1].copy_(torch.where(torch.arange(a.K,device=self.dev)[None,:]<self.size[:,None],0.,-torch.inf))
        a.act.zero_();a.act[:,:self.gates.shape[1]]=self.gates
        a.act[:,-a.A:]=self.std
        for t in (a.M,a.Q,a.mv,a.qv,a.n):t.zero_()
        fresh=[]
        for seed in self.seeds:
            torch.manual_seed(10000*(seed+1)+j)
            v=tr.network(self.A+self.F,1)
            nn.init.orthogonal_(v[-1].weight,1.)
            if self.name=='NIKKEI30':nn.init.zeros_(v[-1].weight)
            fresh.append(torch.cat([x.flatten() for x in params(v,'cpu')]))
        fresh=torch.stack(fresh).to(self.dev).repeat_interleave(6,0)
        old=fresh.clone() if j==0 else self.previous.clone()
        old[0::6]=fresh[0::6];old[2::6,-65:]=fresh[2::6,-65:]
        a.val.copy_(torch.cat([old,fresh],1))
        a.alpha.fill_(1)
        self.rng=np.random.default_rng(811+j)
        return a,L
    @torch.no_grad()
    def check(self):
        a,L=self.setup(0)
        base,gt,lib=self.example
        gate=tr.initial_gate(len(lib));gate.load_state_dict(gt.state_dict());gate.expand_output(len(lib)+1)
        period=self.m.period(self.cuts[0],self.cuts[1]+1)
        actor=tr.MixedActor(period,base.state_dict(),lib,gate,True)
        h=torch.randn(L,self.A).softmax(-1)
        ob=torch.cat([h,torch.arange(L)[:,None]],1)
        target=actor(ob)
        pred=a.actor(a.materials(),h.to(self.dev)[None,:,None],torch.arange(L,device=self.dev))[0,:,0].cpu()
        diff=(pred-target).abs().max().item()
        assert diff<.00025,diff
        print('actor reference',self.name,diff,flush=True)
        del self.example
        return diff
    @torch.no_grad()
    def advance(self,obs,day):
        a=self.net
        self.previous,dist=a.distill(obs,day)
        p=split(a.act,a.ash)
        self.gates=compress(p[:6])
        mass=a.gate(p)[:,:self.L,-1].mean(1)
        w,b,l,c,u,e=p[6:-1]
        new0=torch.cat([w[:,a.A:],b[:,None]],1)
        new1=compress([w[:,:a.A],l,c,u,e])
        xx=self.first[:,1:].flatten(2); yy=self.rest[:,1:]
        nx=new0.flatten(1)
        norms=(xx.square().sum(2)+yy.square().sum(2)).sqrt()
        norm=(nx.square().sum(1)+new1.square().sum(1)).sqrt()
        cos=(xx.bmm(nx.unsqueeze(-1)).squeeze(-1)+yy.bmm(new1.unsqueeze(-1)).squeeze(-1))/(norms*norm[:,None]).clamp_min(1e-15)
        sim,id=cos.max(1)
        valid=(norm>=1e-4*self.norm)&(mass>=.02)
        add=valid&(sim<=.5)
        pos=torch.where(add,self.size,id)
        rows=torch.arange(self.B,device=self.dev)
        for lib,z in [(xx,nx),(yy,new1)]:
            src=lib[rows,pos]
            dst=torch.where(add[:,None],z,.5*(z+src))
            lib[rows,pos]=torch.where(valid[:,None],dst,src)
        gate=split(a.act,a.ash)[:6]
        gate[-2][rows,:,self.size]=torch.where(add[:,None],gate[-2][:,:,-1],0.)
        gate[-1][rows,self.size]=torch.where(add,gate[-1][:,-1],0.)
        gate[-2][:,:,-1].zero_();gate[-1][:,-1].zero_()
        self.gates=compress(gate)
        self.size+=add.long()
        return torch.stack([mass,self.size,valid.float(),add.float(),dist],1)
    def noise(self,j,stream,length,copies):
        z=torch.stack([torch.randn(length,copies,self.A,device=self.dev,generator=torch.Generator(device=self.dev).manual_seed(314159+100000*s+100*j+stream)) for s in self.seeds],dim=1)
        return z.repeat_interleave(6,1)
    @torch.no_grad()
    def evaluate(self,a,L,j,stream=77):
        days=torch.arange(L,device=self.dev)[:,None].expand(-1,16)
        return a.evaluate(days,days==L-1,self.noise(j,stream,L,16))
    def update(self,a,obs,act,adv,ret,lp,daynp):
        ix=torch.as_tensor(groups(daynp,a.D,self.rng),device=self.dev)
        cap=ix.shape[-1]
        if self.graph is None or self.graph['cap']!=cap:
            self.graph=None
            args=[a.new(2000,a.A),a.new(2000,a.A),a.new(2000),a.new(2000),a.new(2000),ix[0].clamp_min(0),ix[0]>=0]
            g=None
            if self.dev=='cuda':
                prev=a.backup()
                for _ in range(3):out=a.minibatch(*args)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                    out=a.minibatch(*args)
                a.restore(prev)
            self.graph=dict(cap=cap,args=args,g=g)
            if g:self.graph['out']=out
        args=self.graph['args'];g=self.graph['g']
        for k,t in enumerate((obs,act,adv,ret,lp)):args[k][:,:t.size(1)].copy_(t)
        idx=ix.clamp_min(0); valid=ix>=0
        stats=a.new(5);mean_grad=torch.zeros_like(a.a);squared=a.new(1)
        steps=len(ix)//10
        for i in range(len(ix)):
            args[-2].copy_(idx[i]);args[-1].copy_(valid[i])
            if g:
                g.replay()
                stat,grad=self.graph['out']
            else:
                stat,grad=a.minibatch(*args)
            with torch.no_grad():
                stats.add_(stat)
                if i<steps:
                    mean_grad.add_(grad)
                    squared.add_(stat[:,2:3])
        gv=squared[:,0]/steps-(mean_grad/steps).square().sum(1)
        return torch.cat([stats/len(ix),gv[:,None]],1)
    @torch.no_grad()
    def train(self,j,limit=10):
        a,L=self.setup(j)
        self.L=L
        hold=a.cash.expand(-1,25,-1)
        outputs=[]; info=None
        for t in range(limit):
            dd,dn,ld=schedule(L,t*80)
            day,done,lastday=[torch.as_tensor(x,device=self.dev) for x in (dd,dn,ld)]
            noise=self.noise(j,t,80,25)
            obs,act,r,last=a.data(hold,day,done,noise)
            if t==0:
                info=a.new(6)
                if j>0:info=a.pilot(obs[:,:1000],r[:,:40],day[:40],done[:40])
                info[:,0]=a.alpha[:,0]
            if t==0 or t==2:
                state=a.backup()
                orig=self.rng.bit_generator.state
                lab,ret,lp,td,av=a.labels(obs[:,:1000],act[:,:1000],r[:,:40],obs[:,1000:1025],day[:40],done[:40],day[40],noise[:40])
                tmp=self.update(a,obs[:,:1000],act[:,:1000],lab,ret,lp,dd[:40])
                outputs.append((2000*t+1000,torch.cat([self.evaluate(a,L,j),tmp,td[:,None],av[:,None]],1)))
                a.restore(state);self.rng.bit_generator.state=orig
            lab,ret,lp,td,av=a.labels(obs,act,r,last,day,done,lastday,noise)
            stats=self.update(a,obs,act,lab,ret,lp,dd)
            if t in [0,4,9]:
                outputs.append(((t+1)*2000,torch.cat([self.evaluate(a,L,j),stats,td[:,None],av[:,None]],1)))
            hold=last
            if t==4:
                main=a.backup();trainobs=obs;trainday=day.flatten()
        if limit>=5:
            a.restore(main)
            if j==0:
                # No transfer is possible at the first alarm. Carry exactly one
                # reset fit per seed to avoid amplifying GPU roundoff later.
                for y in (a.a,a.v):
                    y.copy_(y[::6].repeat_interleave(6,0))
            # Evaluate frozen 10k stage actor & blended critic on the next interval.
            if j+2<len(self.cuts):
                nxt=self.cuts[j+2]-self.cuts[j+1]
                aa=self.getnet(nxt)
                aa.restore(main)
                self.stage(j+1)
                aa.bank.copy_(self.rest)
                aa.mask.copy_(a.mask)
                f=torch.cat([aa.features,torch.ones(aa.D,1,device=self.dev)],1)
                aa.pr.copy_((f@self.first).transpose(1,2))
                forward=self.evaluate(aa,nxt,j,78)
                self.net=a; self.stage(j)
                if aa is a:
                    f=torch.cat([a.features,torch.ones(a.D,1,device=self.dev)],1)
                    a.pr.copy_((f@self.first).transpose(1,2))
            else:forward=a.new(7)
            tail=self.advance(trainobs,trainday)
        else:tail=a.new(5);forward=a.new(7)
        evals=['mc_mse','td_mse','adv_var','reward','target2','bias','return_noise']
        cols=evals+['kl','clip','grad2','norm','vloss','grad_var','train_td','train_adv','alpha','old','fresh','cross','ncal','nfit','mass','size','accepted','added','distill']+['next_'+s for s in evals]
        val=torch.stack([torch.cat([data,info,tail,forward],1) for _,data in outputs]).cpu().numpy()
        assert np.isfinite(val).all()
        if j==0:
            diff=np.abs(val[:,:,:7].reshape(len(outputs),self.S,6,7)-val[:,::6,None,:7]).max()
            print('reset identity max',diff,flush=True)
            assert np.allclose(val[0,:,:7].reshape(self.S,6,7),val[0,::6,None,:7],rtol=.001,atol=1e-5),diff
        records=[]
        for (step,_),z in zip(outputs,val):
            for i,v in enumerate(z):
                records.append(dict(market=self.name,seed=self.seeds[i//6],stage=j+1,days=L,alarm=str(self.m.dates[self.cuts[j+1]])[:10],method=METHODS[i%6],steps=step,**dict(zip(cols,v))))
        return pd.DataFrame(records)
def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in args.market:
        start=time.monotonic()
        task=Runner(name,list(range(args.start,args.start+args.seeds)),args.device)
        err=task.check()
        folder=OUT/args.tag/name/f's{args.start}_{args.seeds}'
        folder.mkdir(exist_ok=True,parents=True)
        conf=dict(args=vars(args),name=name,source=task.source,cuts=task.cuts,check=err,engine=digest(Path('act_ppo.py')),runner=digest(Path('act_run.py')),torch=torch.__version__)
        (folder/'setup.json').write_text(json.dumps(conf,indent=1,default=int))
        for j in range(min(len(task.cuts)-1,args.stages)):
            now=time.monotonic()
            z=task.train(j,args.limit)
            z['seconds']=time.monotonic()-now
            z.to_csv(folder/f'stage{j+1:03d}.csv',index=False)
            print(name,j+1,len(task.cuts)-1,'time %.2f total %.2f mem %.2f'%(time.monotonic()-now,time.monotonic()-start,torch.cuda.max_memory_allocated()/1e9),flush=True)
        del task;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--market',nargs='+',default=NAMES)
    p.add_argument('--seeds',type=int,default=10);p.add_argument('--start',type=int,default=0)
    p.add_argument('--stages',type=int,default=100);p.add_argument('--limit',type=int,default=10,choices=[1,5,10])
    p.add_argument('--tag',default='pilot')
    p.add_argument('--device',default='cuda')
    opt=p.parse_args()
    if opt.device=='cuda':
        with torch.cuda.stream(torch.cuda.Stream()):main(opt)
    else: main(opt)
