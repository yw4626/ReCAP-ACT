"""Two supplemental controls for the ReCAP paper. No editing of the main run."""
import torch,numpy as np
from act_kl_run import PairedRunner, PairAgent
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
