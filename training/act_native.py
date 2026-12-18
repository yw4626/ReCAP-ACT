"""Native SB3 implementation and matched alarm replay without modifying existing ReCAP."""
import copy,random,time,os
from concurrent.futures import ProcessPoolExecutor
from act_run import *
from six_run import setup,directory
from six_methods import Rollouts,update_library
from six_accounts import bounds

class Fusion(nn.Module):
    def __init__(self,old,fresh,method):
        super().__init__()
        self.old=old
        self.fresh=fresh
        self.method=method
        self.register_buffer('alpha',torch.tensor(1.))
    def forward(self,x):
        return self.alpha*self.old(x)+(1-self.alpha)*self.fresh(x)
    def calibrate(self,x,reward,done):
        y=discount(reward[None],done,.99).reshape(-1)
        valid=done.flip(0).int().cumsum(0).flip(0)>0
        fit=(valid&(torch.arange(25)<15)).flatten()
        cal=(valid&(torch.arange(25)>=15)).flatten()
        assert fit.any() and cal.any()
        for net in (self.old,self.fresh):
            opt=torch.optim.Adam(net.parameters(),lr=1e-4,eps=1e-5)
            for _ in range(10):
                opt.zero_grad()
                loss=(net(x[fit]).ravel()-y[fit]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5)
                opt.step()
        with torch.no_grad():
            err1=self.old(x).T-y;err2=self.fresh(x).T-y
            w,*_=mix_weight(err1,err2,torch.tensor([METHODS.index(self.method)]),cal)
            self.alpha.copy_(w[0])
    def collapse(self,x):
        branch=copy.deepcopy(self.old if self.alpha>=.5 else self.fresh)
        target=self(x).detach()
        before=(branch(x)-target).square().mean().item()
        opt=torch.optim.Adam(branch.parameters(),lr=1e-4,eps=1e-5)
        for _ in range(10):
            opt.zero_grad()
            loss=(branch(x)-target).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(branch.parameters(),.5)
            opt.step()
        if (branch(x)-target).square().mean().item()<before:return branch
        return self.old if self.alpha>=.5 else self.fresh

class NativePPO(tr.PPO):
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
        super().train()
        log=self.logger.name_to_value
        actor=self.policy.mlp_extractor.policy_net
        self.records.append(dict(steps=self.num_timesteps,adv_var=av,vloss=float(log['train/value_loss']),
                   kl=float(log['train/approx_kl']),clip=float(log['train/clip_fraction']),
                   alpha=float(net.net.alpha) if isinstance(net.net,Fusion) else 1.))
        self.checks.append((copy.deepcopy(actor.gate),actor.learned_delta()))

def fit_native(history,actor,steps,seed,std,name,method,previous=None):
    """Drop-in PPO fit. Return records, deployment snapshots and a bounded critic state."""
    assert method in METHODS and steps%2000==0
    env=Rollouts(history,name,dict(method='control'))
    model=NativePPO('MlpPolicy',env,n_steps=80,batch_size=256,n_epochs=10,
                    learning_rate=1e-4,ent_coef=.01,vf_coef=.3695,seed=seed,device='cpu',verbose=0)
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

@torch.no_grad()
def forward(name,m,base,lib,context,hist,period,gate,vec,held):
    bank=list(lib)
    mass=float(gate(hist.signals[:-1]).softmax(-1)[:,-1].mean())
    event=update_library(m,name,0,base,bank,gate,vec,mass,context)
    actor=tr.MixedActor(period,base.state_dict(),bank,gate,False)
    result=[]
    for i in range(len(period.dates)-1):
        obs=torch.tensor([[*held,i]],dtype=torch.float32)
        alloc=actor(obs).clamp(*bounds(name)).softmax(-1)[0].double().numpy()
        growth,held=tr.settle(held,alloc,np.r_[1.,period.prices[i+1]/period.prices[i]])
        result.append(np.log(growth))
    return np.mean(result)*10000,event['event'],np.sum(result)*10000,len(result)

def benchmark(seed,name='COMMODITY_ETF',which=(1,27,52)):
    torch.set_num_threads(1)
    job=('formal',name,seed,'control',1)
    m,split,_,base,std,lib,gate,c,spec=setup(job,True)
    directory0=directory(job)
    out=OUT/'native' if name=='COMMODITY_ETF' else OUT/'native_other'/name
    out.mkdir(exist_ok=True,parents=True)
    for j,alarm in enumerate(spec['alarms']):
        ck=torch.load(directory0/f'stage_{j:03d}.pt',weights_only=True)
        path=out/f's{seed}_stage{j+1}.csv'
        if j in which and not path.is_file():
            history=m.period(prev,alarm+1)
            period=m.period(alarm+1,spec['alarms'][j+1]+2)
            rows=[]
            rng=random.Random(517*seed+j)
            order=METHODS.copy();rng.shuffle(order)
            for method in order:
                expanded=copy.deepcopy(gate);expanded.expand_output(len(lib)+1)
                actor=tr.MixedActor(history,base.state_dict(),lib,expanded,True)
                tic=time.perf_counter();cpu=time.process_time()
                logs,checks,final=fit_native(history,actor,10000,seed+1+j,std,name,method,prior)
                elapsed=time.perf_counter()-tic;cpu=time.process_time()-cpu
                assert set(final)==set(prior)
                for line,(gt,vec),base_row in zip(logs,checks,ck['metrics']['rollouts']):
                    bp,event,tot,n=forward(name,m,base,lib,c,history,period,gt,vec,ck['held'].numpy())
                    error=abs(base_row['value_loss']-line['vloss']) if method=='reset' else None
                    if method=='reset':assert error<1e-7,error
                    rows.append(dict(seed=seed,stage=j+1,method=method,**line,forward_bp=bp,decision=event,log_bp=tot,
                                 days=n,seconds=elapsed,cpu_s=cpu,original_loss_error=error))
            pd.DataFrame(rows).to_csv(path,index=False)
            print('native',name,seed,j+1,flush=True)
        if j>=max(which):break
        event=ck['event']
        if event['event']=='append':lib.append(ck['update'])
        elif event['event']=='merge':lib[event['index']]=ck['update']
        assert len(lib)==event['size']
        gate=tr.initial_gate(len(lib));gate.load_state_dict(ck['gate'])
        prior=ck['critic'];prev=alarm
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(benchmark,range(10)))
