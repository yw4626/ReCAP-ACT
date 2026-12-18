"""Two supplemental controls for the ReCAP paper. No editing of the main run."""
import sys,json,time,gc
from pathlib import Path
import torch,numpy as np
from act_kl_run import PairedRunner, PairAgent, OUT as SOURCE, NAMES, digest
DEST=SOURCE.parent/'ackl_paper_v1'
class FreshRunner(PairedRunner):
    @torch.no_grad()
    def setup(self,j):
        a,L=super().setup(j)
        # Initialize both slots fresh; slot 1 is only scratch storage. Only
        # slot 0 can affect predictions, the PPO objective, or GAE.
        a.v[:,:a.v.size(1)//2].copy_(a.v[:,a.v.size(1)//2:].clone())
        a.kind.zero_()
        a.active.fill_(float(j>0))
        if not hasattr(a,'fresh_only'):
            a.fresh_only=True
            def fresh_pilot(obs,r,day,done):
                original=a.v.detach().clone()
                a.kind[1::2]=3
                info=PairAgent.pilot(a,obs,r,day,done)
                a.alpha.fill_(1.)
                assert torch.equal(a.v[0::2],original[0::2])
                assert (a.v[1::2]-original[1::2]).abs().sum(dim=1).min()>0
                info[:,0]=1
                a.kind.zero_()
                return info
            a.pilot=fresh_pilot
        return a,L

def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in NAMES:
        root=DEST/'supplement'/name
        root.mkdir(parents=True,exist_ok=True)
        tick=time.monotonic()
        task=FreshRunner(name,list(range(10)),'cuda')
        ref=json.loads((SOURCE/'main'/name/'s0_10'/'setup.json').read_text())
        assert task.source==ref['source'] and task.cuts==ref['cuts']
        files={'engine':'act_ppo','runner':'act_run','kl_agent':'act_kl_agent','kl_run':'act_kl_run'}
        assert all(ref[k]==digest(Path(f+'.py')) for k,f in files.items())
        cfg=dict(name=name,source=task.source,cuts=task.cuts,check=task.check(),target=ref['target'],torch=torch.__version__,
                 sha256={f:digest(Path(f+'.py')) for f in [*files.values(),'act_paper_ablate']})
        (root/'setup.json').write_text(json.dumps(cfg,indent=2,default=int))
        for j in range(len(task.cuts)-1):
            t=time.monotonic()
            z=task.train(j)
            z.method=z.method.map({'adaptive':'reset_kl','adaptive_kl':'pilot_kl'})
            z['seconds']=time.monotonic()-t
            assert z.alpha.eq(1).all() and z.distill.eq(0).all()
            assert len(z)==100 and np.isfinite(z.select_dtypes('number')).all().all()
            assert (z.end_kl>=0).all() and not z.method.isna().any()
            z.to_csv(root/f'stage{j+1:03d}.csv',index=False)
            if j%5==0 or j==len(task.cuts)-2:print(name,j+1,len(task.cuts)-1,'elapsed %.1f'%(time.monotonic()-tick),flush=True)
        del task;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
