"""Interventions on a frozen V15. Each launch runs one isolated configuration."""
import os,sys
from pathlib import Path
if __name__=='__main__':
    os.environ['DEPLOY_VERSION']='15'
    os.environ['ARM15']=sys.argv[2]
    sys.argv[2]='v15'
arm=os.environ['ARM15']
assert arm in ('full','stock','physics','no_ppo','no_mpc','bank')
if arm=='stock':
    import quick15
    quick15.install()
else:
    import run15
import fieldtest,quick15,hybridfield,joint,blind_gpu,numpy as np
if arm in ('no_mpc','bank'):
    send=quick15.send
    def bypass(sock,msg):
        if msg[0]=='compute':return True
        return send(sock,msg)
    quick15.send=bypass
if arm in ('bank','no_ppo'):
    def direct(self,i,q,v,z,feet,obs):
        u,a,yaw,intr=quick15.Pilot.control(self,i,q,v,z,obs)
        return u,np.zeros(42),intr
    hybridfield.Hybrid.act=direct
if arm=='physics':
    # Keep protected candidates; use generation order for additional physical checks.
    old=joint.Planner.plan
    def physical(self):
        self.sim=None
        return old(self)
    joint.Planner.plan=physical
    def neutral(self,states,prev,phi,seq,scenarios,lead,nav):
        self.ms=0.
        return list(range(len(seq))),np.zeros((len(seq),3,4))
    blind_gpu.Futures.search=neutral
if __name__=='__main__':fieldtest.main()
