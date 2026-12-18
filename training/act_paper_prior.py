"""Equal-KL controls. Inverse error mixing and pilot-tuned carry alone."""
import torch,numpy as np
from act_kl_run import PairedRunner, PairAgent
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
