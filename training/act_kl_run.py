"""Paired replay of M6 and M7. Read act_kl_protocol.md before running."""
from act_run import *
from act_kl_agent import PairAgent,TARGET,normal_kl
BASE=OUT
OUT=BASE.parent/'adaptive_kl_v1'
METHODS=['adaptive','adaptive_kl']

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

class PairedRunner(Runner):
    def __init__(self,name,seeds,device):
        self.name,self.seeds,self.dev=name,seeds,device
        self.S=len(seeds);self.B=2*self.S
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
            self.size[2*j:2*j+2]=len(lib)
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
            self.first[2*j:2*j+2,:len(lib)+1]=bank
            self.rest[2*j:2*j+2,:len(lib)+1]=rest
            if not j:
                self.example=base,g,lib
            del w,x,lib,base
        self.std,self.norm,self.gates=[torch.stack(t).to(self.dev).repeat_interleave(2,0) for t in (self.std,self.norm,self.gates)]
    @torch.no_grad()
    def getnet(self,L):
        D=24 if L<=24 else 36 if L<=36 else 56
        if self.net is None or self.net.D!=D:
            self.graph=None
            a=PairAgent(self.S,self.A,self.F,self.m.signals.shape[1],self.K,D,self.dev,self.name=='DOW30')
            self.net=a
        return self.net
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
        fresh=torch.stack(fresh).to(self.dev).repeat_interleave(2,0)
        old=fresh.clone() if j==0 else self.previous.clone()
        a.active.zero_()
        if j>0:a.active[1::2]=1
        a.val.copy_(torch.cat([old,fresh],1))
        a.alpha.fill_(1)
        self.rng=np.random.default_rng(811+j)
        return a,L
    def noise(self,j,stream,length,copies):
        z=torch.stack([torch.randn(length,copies,self.A,device=self.dev,generator=torch.Generator(device=self.dev).manual_seed(314159+100000*s+100*j+stream)) for s in self.seeds],dim=1)
        return z.repeat_interleave(2,1)
    def update(self,a,obs,act,adv,ret,lp,daynp):
        ix=torch.as_tensor(groups(daynp,a.D,self.rng),device=self.dev)
        index,location=packed(daynp,a.D,self.dev)
        mu0,sd0=a.distributions(obs,index,location)
        a.oldmu[:,:obs.size(1)].copy_(mu0)
        a.oldsd.copy_(sd0)
        old_actor=a.a.detach().clone()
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
        stats=a.new(8);mean_grad=torch.zeros_like(a.a);squared=a.new(1)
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
        mu1,sd1=a.distributions(obs,index,location)
        d=normal_kl(mu0,a.oldsd[:,None],mu1,sd1[:,None])
        move=(a.a-old_actor).norm(dim=1)
        return torch.cat([stats/len(ix),gv[:,None],d.mean(1,keepdim=True),d.amax(1,keepdim=True),move[:,None]],1)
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
                    y.copy_(y[::2].repeat_interleave(2,0))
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
        cols=evals+['kl','clip','grad2','norm','vloss','batch_exact','above','penalty','grad_var','end_kl','state_max_kl','move','train_td','train_adv','alpha','old','fresh','cross','ncal','nfit','mass','size','accepted','added','distill']+['next_'+s for s in evals]
        val=torch.stack([torch.cat([data,info,tail,forward],1) for _,data in outputs]).cpu().numpy()
        assert np.isfinite(val).all()
        if j==0:
            diff=np.abs(val[:,:,:7].reshape(len(outputs),self.S,2,7)-val[:,::2,None,:7]).max()
            print('reset identity max',diff,flush=True)
            assert np.allclose(val[0,:,:7].reshape(self.S,2,7),val[0,::2,None,:7],rtol=.001,atol=1e-5),diff
        records=[]
        for (step,_),z in zip(outputs,val):
            for i,v in enumerate(z):
                records.append(dict(market=self.name,seed=self.seeds[i//2],stage=j+1,days=L,alarm=str(self.m.dates[self.cuts[j+1]])[:10],method=METHODS[i%2],steps=step,**dict(zip(cols,v))))
        return pd.DataFrame(records)
def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in args.market:
        start=time.monotonic()
        task=PairedRunner(name,list(range(args.start,args.start+args.seeds)),args.device)
        err=task.check()
        folder=OUT/args.tag/name/f's{args.start}_{args.seeds}'
        folder.mkdir(exist_ok=True,parents=True)
        conf=dict(args=vars(args),name=name,source=task.source,cuts=task.cuts,check=err,engine=digest(Path('act_ppo.py')),runner=digest(Path('act_run.py')),torch=torch.__version__)
        roots=sorted((BASE/'main'/name).glob('s*/setup.json'))
        old=[json.loads(z.read_text()) for z in roots]
        assert all(z['cuts']==task.cuts and z['runner']==conf['runner'] and z['engine']==conf['engine'] for z in old)
        assert all(x in sum([z['source'] for z in old],[]) for x in task.source)
        conf.update(kl_agent=digest(Path('act_kl_agent.py')),kl_run=digest(Path('act_kl_run.py')),target=TARGET)
        (folder/'setup.json').write_text(json.dumps(conf,indent=1,default=int))
        for j in range(min(len(task.cuts)-1,args.stages)):
            now=time.monotonic()
            z=task.train(j,args.limit)
            assert (z.end_kl>=0).all() and not z[z.method=='adaptive'].penalty.any()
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

