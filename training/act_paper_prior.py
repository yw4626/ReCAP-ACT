"""Equal-KL controls. Inverse error mixing and pilot-tuned carry alone."""
import sys,json,time,gc
from pathlib import Path
import torch,numpy as np
from act_kl_run import PairedRunner, PairAgent, OUT as SOURCE, NAMES, digest
DEST=SOURCE.parent/'ackl_paper_v1'
class PriorRunner(PairedRunner):
    @torch.no_grad()
    def setup(self,j):
        a,L=super().setup(j)
        a.kind[::2]=4
        a.kind[1::2]=0
        a.active.fill_(float(j>0))
        if not hasattr(a,'pilot_old_only'):
            a.pilot_old_only=True
            def prior_pilot(obs,r,day,done):
                # Warm both candidates. Ignore the second branch completely
                # in the carry-only arm, including collapse to the next stage.
                a.kind[1::2]=3
                info=PairAgent.pilot(a,obs,r,day,done)
                a.alpha[1::2]=1.
                a.kind[1::2]=0
                info[1::2,0]=1
                return info
            a.pilot=prior_pilot
        return a,L

def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in NAMES:
        root=DEST/'prior'/name
        root.mkdir(parents=True,exist_ok=True)
        tick=time.monotonic()
        task=PriorRunner(name,list(range(10)),'cuda')
        ref=json.loads((SOURCE/'main'/name/'s0_10'/'setup.json').read_text())
        assert task.source==ref['source'] and task.cuts==ref['cuts']
        files={'engine':'act_ppo','runner':'act_run','kl_agent':'act_kl_agent','kl_run':'act_kl_run'}
        assert all(ref[k]==digest(Path(f+'.py')) for k,f in files.items())
        cfg=dict(name=name,source=task.source,cuts=task.cuts,check=task.check(),target=ref['target'],torch=torch.__version__,
                 sha256={f:digest(Path(f+'.py')) for f in [*files.values(),'act_paper_prior']})
        (root/'setup.json').write_text(json.dumps(cfg,indent=2,default=int))
        for j in range(len(task.cuts)-1):
            t=time.monotonic()
            z=task.train(j)
            z.method=z.method.map({'adaptive':'inverse_kl','adaptive_kl':'oldpilot_kl'})
            z['seconds']=time.monotonic()-t
            q=z[z.method=='oldpilot_kl']
            assert q.alpha.eq(1).all() and q.distill.eq(0).all()
            q=z[z.method=='inverse_kl']
            if j>0: np.testing.assert_allclose(q.alpha,q.fresh/(q.old+q.fresh),atol=1e-6)
            assert len(z)==100 and np.isfinite(z.select_dtypes('number')).all().all()
            assert (z.end_kl>=0).all() and not z.method.isna().any()
            z.to_csv(root/f'stage{j+1:03d}.csv',index=False)
            if j%5==0 or j==len(task.cuts)-2:print(name,j+1,len(task.cuts)-1,'elapsed %.1f'%(time.monotonic()-tick),flush=True)
        del task;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
