"""V8: use the V7 reflex, with hysteretic switching and momentum-limited support."""
import numpy as np
from race7 import Pilot as Stable
from race7_worker import Blind,serve
from guard_bank import Observer as BaseObserver

class FootEvidence(BaseObserver):
    """Handle the first patch of new support even with dry contacts on the other foot."""
    def update(self,sample):
        hit,slip=super().update(sample)
        if sample[9]>.04 and sample[10]>120 and sample[11]>=3 and not self.wet:
            self.mu=sample[9];self.wet=True;self.normal=0;self.travel=0;slip=True
        return hit,slip

class Pilot(Stable):
    def __init__(self,*args):
        super().__init__(*args)
        self.obs=FootEvidence(self.obs.last,self.obs.mass)
        self.load=0.
        self.arm_state=0.

    def adjust(self,ctrl,a,i):
        age=i-self.shock
        if age==0:self.load=0.
        if self.obs.struck:self.load+=self.obs.fy*.02
        if age<42:
            # Support shifts only if the measured outward motion is large.
            sign=np.sign(self.load)
            error=sign*(self.L[7]+.65*self.b.d.qpos[1])
            risk=float(np.clip((error-.55)/1.3,0.,1.))
            roll=(self.L[0]-self.L[3])
            target=np.clip(.014*roll-.009*self.L[3],-.15,.15)*risk
            self.arm_state=.55*self.arm_state+.45*target
            self.arm=self.arm_state
            ctrl[14]+=self.arm;ctrl[18]+=self.arm
            # Shift the airborne foot, returning to neutral ahead of landing.
            if age<22 and abs(self.load)>38:
                for leg,z in enumerate([self.L[11],self.L[14]]):
                    high=float(np.clip((z-.11)/.20,0.,1.))
                    ctrl[6*leg+1]+=high*sign*.14*risk
                    ctrl[6*leg+5]-=high*sign*.05*risk
        else:self.arm_state=0.
        return ctrl

class Switch(Blind):
    def extras(self,seq,mid,r,wet):
        if wet:return
        sign=np.sign(r['impulse'] or mid.d.qvel[1] or mid.d.qpos[1])
        # Half capture, conservative continuation and a delayed second step.
        seq[4]=.6*seq[3]+.4*seq[0]
        seq[5]=.45*seq[1]+.55*seq[2]
        seq[6]=seq[2]
        seq[6,:7,3:6]=[.36,.3*sign,-.07]
        seq[6,7:15,3:6]=[.22,.18*sign,.08]
        seq[7]=seq[1]
        seq[7,:12,0]=np.maximum(2.45,seq[7,:12,0]-.6)
        seq[7,:10,1:3]=-.55*sign

    def select(self,rank,stats,high,wet,r):
        if wet:return super().select(rank,stats,high,wet,r)
        quality=.45*stats[:,:,0].mean(1)+.55*stats[:,:,0].min(1)
        candidates=[3,4,5,6,7]
        if not high:candidates+=rank[:4]
        alt=max([i for i in candidates if i>=3],key=lambda x:quality[x])
        return [0,1,2,alt]

    def action_name(self,x,wet):
        if wet:return super().action_name(x,wet)
        return {4:'half',5:'stabilize',6:'two_step',7:'brake'}.get(x,super().action_name(x,wet))

    def choose(self,robust,scores,out,ids,r,wet,high):
        if wet:return super().choose(robust,scores,out,ids,r,wet,high)
        # Stay with a viable tail under small score fluctuations. If a branch
        # fails in a sampled world, rank by viability before progress.
        fail=np.isin(out[:,:,5],[1,2]).sum(1)
        stable=robust.copy()
        stable-=.50*np.maximum(0,abs(out[:,:,1]+.25*out[:,:,7]).max(1)-.78)
        stable-=.65*np.maximum(0,.80-out[:,:,3].min(1))
        stable[1]+=.04
        best=int(np.argmax(stable-60*fail))
        hold=int(np.argmax((stable-60*fail)[:3]))
        if fail[1]==fail[best] and stable[best]-stable[1]<.085:
            return 1,'hold'
        if best==3 and fail[best]==fail[hold]:
            if stable[best]-stable[hold]<(.035 if high else .1):return hold,'hysteresis'
        return best,'recover' if fail[best]<fail[hold] else 'compete'

def worker(sock,urgent):serve(sock,urgent,Switch)
