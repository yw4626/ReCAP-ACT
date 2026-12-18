"""Paired SB3 replay with the same penalty, sampling and stored ReCAP actors."""
from act_native import *
from act_kl_agent import normal_kl,penalty,TARGET
PAIRS=['adaptive','adaptive_kl','tight','loose','inverse_kl']
ROOT=OUT.parent/'ackl_paper_v1'
class KLPPO(tr.PPO):
    def train(self):
        b=self.rollout_buffer
        net=self.policy.mlp_extractor.value_net
        if not self.records and isinstance(net.net,Fusion):
            ob=torch.as_tensor(b.observations)
            inp=ob[:40].flatten(0,1)
            x=torch.cat([inp[:,:-1],net.features[inp[:,-1].long()]],1)
            terminal=torch.as_tensor(b.episode_starts[1:41]).bool()
            net.net.calibrate(x,torch.as_tensor(b.rewards[:40]),terminal)
            with torch.no_grad():
                b.values[:]=net(ob.flatten(0,1)).reshape(b.values.shape).numpy()
                last=net(torch.as_tensor(self._last_obs))
                b.compute_returns_and_advantage(last,self._last_episode_starts)
        av=float(b.advantages.var())
        # Precompute the frozen diagonal normal on rollout states in SB3 flat-buffer order.
        p=self.policy
        obs=torch.as_tensor(b.swap_and_flatten(b.observations))
        @torch.no_grad()
        def means():
            return torch.cat([p.mlp_extractor.policy_net(x) for x in obs.split(250)])
        mu0=means()
        sd0=p.log_std.detach().clone()
        with torch.no_grad():
            h0=p.mlp_extractor.policy_net(self.probe)
        get_batch=b._get_samples
        evaluate=p.evaluate_actions
        vals=[]
        def get(indices,*args,**kwargs):
            self.anchor=mu0[indices]
            return get_batch(indices,*args,**kwargs)
        def assess(x,action):
            value,logp,entropy=evaluate(x,action)
            mu=p.action_dist.distribution.loc
            assert mu.shape==self.anchor.shape
            d=normal_kl(self.anchor,sd0,mu,p.log_std).mean()
            vals.append(float(d.detach()))
            # SB3's entropy term is -ent_coef*mean(entropy). This adds the
            # KL loss without changing logp, GAE, clip, or optimizers. The SB3
            # entropy_loss log now includes the penalty and is not used.
            if self.constrain:
                entropy=entropy-(d-self.threshold).relu().square()/(2*self.threshold)/self.ent_coef
            return value,logp,entropy
        b._get_samples=get
        p.evaluate_actions=assess
        try:
            super().train()
        finally:
            del b._get_samples,p.evaluate_actions
            self.anchor=None
        assert len(vals)==80
        end=float(normal_kl(mu0,sd0,means(),p.log_std.detach()).mean())
        
        with torch.no_grad():
            h1=p.mlp_extractor.policy_net(self.probe)
            k=normal_kl(h0,sd0,h1,p.log_std.detach()).mean().item()
            w0=h0.clamp(*self.limits).softmax(-1)
            w1=h1.clamp(*self.limits).softmax(-1)
            shift=0.5*(w1-w0).abs().sum(-1).mean().item()
            maxsd=p.log_std.detach().exp().max().item()
            assert shift<=maxsd*np.sqrt(k)/2+1e-6
        log=self.logger.name_to_value
        actor=self.policy.mlp_extractor.policy_net
        self.records.append(dict(steps=self.num_timesteps,probe_kl=k,probe_tv=shift,maxsd=maxsd,nprobe=len(h0),threshold=self.threshold,end_kl=end,above=float(np.mean(np.array(vals)>self.threshold)),batch_exact=float(np.mean(vals)),adv_var=av,vloss=float(log['train/value_loss']),
                   kl=float(log['train/approx_kl']),clip=float(log['train/clip_fraction']),
                   alpha=float(net.net.alpha) if isinstance(net.net,Fusion) else 1.))
        self.checks.append((copy.deepcopy(actor.gate),actor.learned_delta()))

def fit_native(history,actor,steps,seed,std,name,method,previous=None):
    """Drop-in PPO fit. Return records, deployment snapshots and a bounded critic state."""
    assert method in PAIRS and steps%2000==0
    enable=method!='adaptive' and previous is not None
    tau={'tight':.004,'loose':.016}.get(method,.008)
    method="inverse" if method=="inverse_kl" else "adaptive"
    env=Rollouts(history,name,dict(method='control'))
    model=KLPPO('MlpPolicy',env,n_steps=80,batch_size=256,n_epochs=10,
                    learning_rate=1e-4,ent_coef=.01,vf_coef=.3695,seed=seed,device='cpu',verbose=0)
    model.constrain=enable
    model.threshold=tau
    model.limits=bounds(name)
    # Local generator never changes training RNG. Same synthetic holdings for all arms.
    di=np.repeat(np.arange(len(history.dates)-1),8)
    hold=np.random.default_rng(723894+seed).dirichlet(np.ones(env.assets),len(di))
    model.probe=torch.tensor(np.c_[hold,di],dtype=torch.float32)
    model.records=[];model.checks=[]
    p=model.policy
    crit=tr.network(history.features.shape[1]+env.assets,1)
    nn.init.orthogonal_(crit[-1].weight,1.)
    if name=='NIKKEI30':
        nn.init.zeros_(crit[-1].weight);nn.init.zeros_(crit[-1].bias)
    if method!='reset' and previous is not None:
        fresh=copy.deepcopy(crit)
        crit.load_state_dict({k:v for k,v in previous.items() if method!='hidden' or not k.startswith('4.')},strict=method!='hidden')
        if method in METHODS[3:]:crit=Fusion(crit,fresh,method)
    p.mlp_extractor.value_net=tr.IndexedNet(history,crit)
    p.value_net=nn.Identity()
    p.mlp_extractor.policy_net=actor
    p.action_net=nn.Identity()
    with torch.no_grad():p.log_std.copy_(std)
    p.optimizer=torch.optim.Adam(p.parameters(),lr=1e-4,eps=1e-5)
    model.learn(steps)
    assert model.num_timesteps==steps
    if isinstance(crit,Fusion):
        obs=torch.as_tensor(model.rollout_buffer.observations)
        x=torch.cat([obs[:,:-1],history.features[obs[:,-1].long()]],1)
        crit=crit.collapse(x)
    return model.records,model.checks,copy.deepcopy(crit.state_dict())

def benchmark(seed,name='COMMODITY_ETF',which=(1,27,52)):
    torch.set_num_threads(1)
    job=('formal',name,seed,'control',1)
    m,split,_,base,std,lib,gate,c,spec=setup(job,True)
    directory0=directory(job)
    out=ROOT/'probes'/name
    saved=pd.read_csv(OUT.parent/'adaptive_kl_v1'/'native_all.csv')
    reference=saved[(saved.market==name)&(saved.seed==seed)].set_index(['stage','steps','method'])
    out.mkdir(exist_ok=True,parents=True)
    for j,alarm in enumerate(spec['alarms']):
        ck=torch.load(directory0/f'stage_{j:03d}.pt',weights_only=True)
        path=out/f's{seed}_stage{j+1}.csv'
        if j in which and not path.is_file():
            history=m.period(prev,alarm+1)
            period=m.period(alarm+1,spec['alarms'][j+1]+2)
            rows=[]
            rng=random.Random(517*seed+j)
            order=PAIRS.copy();rng.shuffle(order)
            for method in order:
                expanded=copy.deepcopy(gate);expanded.expand_output(len(lib)+1)
                actor=tr.MixedActor(history,base.state_dict(),lib,expanded,True)
                tic=time.perf_counter();cpu=time.process_time()
                logs,checks,final=fit_native(history,actor,10000,seed+1+j,std,name,method,prior)
                elapsed=time.perf_counter()-tic;cpu=time.process_time()-cpu
                assert set(final)==set(prior)
                for line,(gt,vec),base_row in zip(logs,checks,ck['metrics']['rollouts']):
                    bp,event,tot,n=forward(name,m,base,lib,c,history,period,gt,vec,ck['held'].numpy())
                    error=None
                    if method in PAIRS[:2]:
                        ref=reference.loc[j+1,line['steps'],method]
                        error=max(abs(ref[k]-line[k]) for k in ('vloss','adv_var','alpha','kl','clip','end_kl'))
                        assert abs(ref.forward_bp-bp)<1e-6 and error<1e-7,(name,seed,j,ref.forward_bp,bp,error)
                    rows.append(dict(seed=seed,stage=j+1,method=method,**line,forward_bp=bp,decision=event,log_bp=tot,
                                 days=n,seconds=elapsed,cpu_s=cpu,archived_error=error,market=name))
            pd.DataFrame(rows).to_csv(path,index=False)
            print('native',name,seed,j+1,flush=True)
        if j>=max(which):break
        event=ck['event']
        if event['event']=='append':lib.append(ck['update'])
        elif event['event']=='merge':lib[event['index']]=ck['update']
        assert len(lib)==event['size']
        gate=tr.initial_gate(len(lib));gate.load_state_dict(ck['gate'])
        prior=ck['critic'];prev=alarm

def go(job):
    benchmark(*job)
if __name__=='__main__':
    # Fixed historical starts from act_native.py and act_other.py.
    jobs=[(s,) for s in range(10)]
    for m,count in ([] if '--all' not in sys.argv else [('NAS100',55),('DOW30',54),('NIKKEI30',49)]):
        ids=np.rint(np.linspace(1,count-2,9)).astype(int)
        jobs.extend((0,m,tuple(ids[j::3])) for j in range(3))
    with ProcessPoolExecutor(3) as pool:list(pool.map(go,jobs))
