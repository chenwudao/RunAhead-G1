"""V9: state-conditioned reflex, phased recovery and a guarded last straight.
No course identifier, absolute event clock or simulator data in the search key.
"""
from guard_bank import Bank
from race7_worker import serve
from race8 import Pilot as Adaptive,Switch
from primitives import features
from runner import ROOT
from rt_planner import blank
import numpy as np,time

class Reflex:
    def __init__(self,lib):
        self.delegate=lib
        z=np.load(ROOT/'race9_reflex.npz')
        self.features=z['keys']
        self.corrections=z['cmd']
        self.gains=z['metrics'][:,0]
        # Mirror positions, velocities, force and phase together.
        f=self.features.copy()
        f[:,[0,1,2,5,7,9,11,13,-1]]*=-1
        mirror=[6,7,8,9,10,11,0,1,2,3,4,5,12,17,18,19,20,13,14,15,16]
        signs=np.array([1,-1,-1,1,1,-1]*2+[-1]+[1,-1,-1,1]*2)
        for start in [14,35]:
            f[:,start:start+21]=self.features[:,start:start+21][:,mirror]*signs
        v=self.corrections.copy()
        v[:,:,[1,2,4]]*=-1
        v[:,:,6:]=self.corrections[:,:,6:][:,:,mirror]*signs
        self.features=np.vstack((self.features,f))
        self.corrections=np.vstack((self.corrections,v))
        self.gains=np.tile(self.gains,2)

    def lookup(self,b,kind,load=0.,distance=0.,mu=1.,blend=True):
        cmd,info=self.delegate.lookup(b,kind,load,distance,mu,blend)
        if kind!='impact':return cmd,info
        x=features(b.d.qpos,b.d.qvel,b.phase+b.d.time/b.p.get_total_time(),0.,load)
        diff=self.features-x
        diff[:,0:2]*=1.5
        diff[:,-1]*=1.1
        d=np.sum(diff**2,axis=1)
        idx=d.argsort()[:4]
        wt=np.exp(-(d[idx]-d[idx[0]])/.23);wt/=wt.sum()
        benefit=np.clip(self.gains[idx]/1.5,0.,1.)
        alpha=.84*np.exp(-.36*d[idx[0]])*np.clip((abs(load)-300)/170,0,1)
        cmd[:4]+=np.einsum('i,ijk->jk',wt*benefit*alpha,self.corrections[idx])
        cmd[:,0]=cmd[:,0].clip(1.9,3.7)
        cmd[:,1:3]=cmd[:,1:3].clip(-.75,.75)
        cmd[:,3:6]=cmd[:,3:6].clip(-.56,.56)
        info['reflex']=[idx.tolist(),wt.tolist(),float(alpha),float(wt@benefit)]
        return cmd,info

class Pilot(Adaptive):
    def __init__(self,phase,sockets,bank,variant,v0):
        super().__init__(phase,sockets,Reflex(bank),variant,v0)

    def adjust(self,ctrl,a,i):
        # Apply arm/foot assistance only in a sustained outward excursion.
        if i==self.shock:self.load=0.
        if self.obs.struck:self.load+=self.obs.fy*.02
        if not 0<=i-self.shock<36:return ctrl
        d=np.sign(self.load)
        vy=self.L[7]
        escape=d*(self.b.d.qpos[1]+.29*vy)
        risk=np.clip((escape-.24)/.42,0.,1.)
        if abs(self.load)>32 and risk>0:
            l=int(d>0)
            swing=np.clip((self.L[11+l*3]-.12)/.18,0.,1.)
            ctrl[l*6+1]+=swing*d*.13*risk
            ctrl[l*6+5]-=swing*d*.04*risk
            self.arm=float(np.clip((self.L[0]-1.6*self.L[3])*.011,-.11,.11)*risk)
            ctrl[14]+=self.arm;ctrl[18]+=self.arm
        return ctrl

class Robust(Switch):
    def depth(self,r,wet):
        if r['first']:return 8
        return 24 if wet else 26

    def extras(self,seq,mid,r,wet):
        super().extras(seq,mid,r,wet)
        if wet:
            # Different stride widths and support angles. Compare before switching.
            seq[4:7]=seq[0]
            seq[4:7,:10,3]+=np.array([-.07,.08,.04])[:,None]
            seq[4:7,:10,5]+=np.array([-.1,-.08,.09])[:,None]
            return
        sign=np.sign(mid.d.qvel[1]+.9*mid.d.qpos[1])
        seq[8]=.5*seq[2]+.5*seq[0]
        seq[8,:10,1:3]=-.68*sign
        seq[8,:10,3:6]=[.31,.24*sign,.03]
        seq[9]=seq[8];seq[9,:9,4]=.05*sign
        seq[10]=seq[4];seq[10,:8,2]=-.7*sign
        seq[11]=blank()

    def select(self,rank,stats,high,wet,r):
        merit=.35*stats[:,:,0].mean(1)+.65*stats[:,:,0].min(1)
        if wet:
            return [0,1,2,max([3,4,5,6]+rank[:4],key=lambda j:merit[j] if j>2 else -1e9)]
        options=[3,4,5,6,7,8,9,10,11]+rank[:6]
        j=max([i for i in options if i>2],key=lambda i:merit[i])
        return [0,1,2,j]

    def action_name(self,x,wet):
        if wet and x in (4,5,6):return 'grip'
        return {8:'catch',9:'brace',10:'half',11:'release'}.get(x,super().action_name(x,wet))

    def choose(self,robust,scores,out,ids,r,wet,high):
        fail=np.isin(out[:,:,5],[1,2]).sum(1)
        margin=out[:,:,4]
        # Worst lateral capture point across the three distinct futures.
        edge=np.abs(out[:,:,1]+.22*out[:,:,7])
        risk=1.2*np.maximum(edge-.74,0)+.65*np.maximum(margin-.84,0)
        risk+=np.maximum(.80-out[:,:,3],0)+np.maximum(.58-out[:,:,2],0)
        merit=.38*scores.mean(1)+.62*scores.min(1)-risk.max(1)-65*fail
        if wet:
            merit[0]+=.06
        best=int(merit.argmax())
        current=int(merit[:3].argmax())
        if best==3 and fail[3]==fail[current] and merit[3]-merit[current]<(.04 if high else .08):
            return current,'gate'
        if not high and best!=1 and not fail[1] and merit[best]-merit[1]<.02:return 1,'hold'
        return best,'worst_case'

    def decide(self,r):
        if self.reg is None or r['kind']!='sprint':return super().decide(r)
        # The regular worker is independent of emergency planning. Reuse its
        # initial physics budget for a longer terminal comparison.
        from guard_worker import load_state,forward
        tic=time.monotonic_ns()
        b,t=self.b,self.t
        load_state(b,r)
        b.m.geom('floor').friction[0]=r['mu']
        for i in range(r['lead']):forward(b,t,r['buffer'][i],0.)
        ref=b.d.qpos.copy()
        n=12;h=36
        plans=np.tile(blank(),(n,1,1))
        plans[1,:10]=r['buffer'][10:20]
        alt=self.rng.uniform([-.15,-.13,-.1,-.12,-.12,-.2],[.16,.20,.1,.12,.12,.2],(n-2,6))
        plans[2:,:10,3]=alt[:,0,None];plans[2:,:10,5]=alt[:,1,None]
        plans[2:,:10,1:3]=alt[:,None,2:4]
        for leg,sgn in enumerate([1,-1]):
            plans[2:,:10,6+6*leg]=sgn*alt[:,4,None]
            plans[2:,:10,19+4*leg]=sgn*alt[:,5,None]
        result=self.reg.ph.evaluate(plans)
        score=result[:,0]+(h-result[:,6])*.074-.07*result[:,4]-.08*result[:,8]
        score-=80*np.isin(result[:,5],[1,2])+5*np.maximum(.62-result[:,2],0)+3*np.maximum(.87-result[:,3],0)
        k=int(score.argmax())
        meta=dict(frame=r['frame'],target=r['frame']+r['lead'],epoch=r['epoch'],kind='sprint',start=tic,
                  observed=r['observed'],request=r['request'],ready=time.monotonic_ns(),selected='sprint',pick=k,
                  checked=n,cuda_ms=0.,candidates=0,uid=-1,match=None)
        return 'plan',meta,plans[k],ref

def worker(sock,urgent):serve(sock,urgent,Robust)
