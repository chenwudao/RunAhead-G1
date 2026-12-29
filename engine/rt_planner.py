"""One GPU worker. No sleeps or locks in the simulation process for planner IPC."""
import socket,pickle,time,os
import numpy as np
from torch import set_num_threads,inference_mode
from rt_cuda import Emergency,Batch
from primitives import Library,L
from step_physics import StepSim,execute
from contact import offsets
from recovery import cost,landing
from track import mj,Track
from joint import Planner,NOM
clock=time.monotonic_ns
SPEC=mj.mjtState.mjSTATE_INTEGRATION

def blank(n=L):
    a=np.zeros((n,27));a[:,0]=3.7
    return a

def shift(seq,n):
    a=blank()
    if n<len(seq):a[:len(seq)-n]=seq[n:]
    return a

def send(sock,data):
    try:sock.send(pickle.dumps(data,protocol=5));return True
    except BlockingIOError:return False

def read(sock):
    try:return pickle.loads(sock.recv(200000))
    except BlockingIOError:return None

def snapshot(b):
    a=np.empty(mj.mj_stateSize(b.m,SPEC));mj.mj_getState(b.m,b.d,a,SPEC)
    return a

def restore(b,a,prev):
    mj.mj_setState(b.m,b.d,a,SPEC);mj.mj_forward(b.m,b.d)
    b.prev=prev

class Forecaster:
    def __init__(self,b,t,normal,emergency,lib,launch,enabled):
        self.b=b;self.t=t;self.lib=lib;self.enabled=enabled
        self.normal=Planner(t,b,normal)
        self.ph=StepSim(b,t)
        self.normal.phys=self.ph_adapter()
        self.normal.propose(0) # first 200 ms is the launch primitive
        self.normal.last=launch[:6]
        self.mat=offsets(b)
        self.emergency=emergency
        self.burst=emergency
        self.recovery_started=False
        self.rng=np.random.default_rng(721)

    def ph_adapter(self):
        c=self.ph
        class Adapter:
            ctx=c.ctx
            def run(self,actions,H):
                seq=np.zeros((len(actions),H,27))
                seq[:,:10,:6]=actions[:,None,:6];seq[:,10:,:6]=actions[:,None,6:]
                return c.evaluate(seq,self.ctx[-1])[:,:10]
        return Adapter()

    def decide(self,req):
        b,t=self.b,self.t
        start=clock()
        restore(b,req['state'],req['prev'])
        lead=req['lead']
        force=req['impulse']
        for i in range(lead):
            a=req['buffer'][i]
            yaw=max(-.75,min(.75,t.nav(b,a[0])+a[1]))
            obs=b.obs(a[0],yaw);obs[0,7]=float(2*a[2])
            b.prev=b.p.policy(obs)[0].numpy()
            b.d.xfrc_applied[16,1]=force if i<4 else 0.
            b.d.ctrl[:]=(b.p.default_joint_angles+b.p.action_scale*b.prev)[b.order]+self.mat@a[3:6]+a[6:]
            mj.mj_step(b.m,b.d,nstep=b.steps)
        ref=b.d.qpos.copy()
        typ=req['kind']
        meta=dict(frame=req['frame'],target=req['frame']+lead,epoch=req['epoch'],kind=typ,start=start,observed=req['observed'],request=req['request'])
        backup=shift(req['buffer'],lead)
        b.d.xfrc_applied[:]=0
        if typ in ('balance','wet'):
            wet=typ=='wet'
            dist,prior,uid=self.lib.lookup(b,t,typ) if self.enabled else (999.,backup,-1)
            if dist>3.:
                uid=-1;prior=backup
            remain=force if force and lead<4 else 0.
            gpu=self.burst if not self.recovery_started else self.emergency
            self.recovery_started=True
            seq,metrics,ids=gpu.search(b,t,self.rng,prior,backup,remain,wet)
            b.d.xfrc_applied[16,1]=remain
            H=10 if force else 16
            r=self.ph.evaluate(seq[:,:H,:],max(0,4-lead) if remain else 0)
            score,foot=cost(r,H,wet)
            score+=.05*metrics[:,0]
            score[1]+=.12
            if dist<1e-3 and not r[0,5] in (1,2):
                score[0]+=4.
            elif dist<.48:score[0]+=.25
            j=int(score.argmax())
            action=seq[j].copy()
            meta.update(cuda_ms=gpu.ms,candidates=gpu.N,steps=gpu.H,checked=len(seq),uid=uid,
                        match=dist,pick=ids[j],selected=('library' if uid>=0 else 'tail') if j==0 else
                        ('tail' if j==1 else 'nominal' if j<=3 else 'gpu'),
                        pred=r[j,:12].tolist(),landing=foot[j].tolist(),alternatives=ids,
                        neural=metrics.tolist(),scores=score.tolist())
        else:
            p=self.normal.plan()
            action=blank()
            action[:10,:6]=p['action']
            # finish kick: recheck faster alternatives before executing them
            s=t.metrics(b)[0]
            if typ=='sprint':
                plan=np.tile(action,(12,1,1))
                plan[1:,:,:]=blank()
                alt=self.rng.uniform([-.18,-.13,-.16,-.12,-.15,-.15],[.15,.2,.16,.12,.15,.15],(10,6))
                plan[2:,:10,3]=alt[:,0,None];plan[2:,:10,5]=alt[:,1,None]
                plan[2:,:10,1:3]=alt[:,None,2:4]
                for leg,sign in enumerate((1,-1)):
                    plan[2:,:10,6+6*leg]=sign*alt[:,4,None]
                    plan[2:,:10,19+4*leg]=sign*alt[:,5,None]
                verdict=self.ph.evaluate(plan[:,:26])
                score=verdict[:,0]+(26-verdict[:,6])*.074-.10*verdict[:,4]
                score[(verdict[:,2]<.59)|(verdict[:,3]<.8)|(verdict[:,4]>.9)]=-1e4
                if score.max()>-100:action=plan[int(score.argmax())]
            meta.update(cuda_ms=p['cuda_ms'],candidates=128,checked=12+(12 if typ=='sprint' else 0),
                        selected=typ,uid=-1,match=None,pick=p['index'])
        meta['ready']=clock()
        return ('plan',meta,action,ref)

@inference_mode()
def worker(sock,urgent):
    set_num_threads(1)
    os.sched_setaffinity(0,set(range(2,16) if urgent else range(16,32)) & os.sched_getaffinity(0))
    lib=Library()
    sock.setblocking(True)
    normal=emergency=burst=None
    while True:
        m=pickle.loads(sock.recv(200000))
        if m[0]=='quit':break
        if m[0]=='flush':
            send(sock,('ok',));continue
        if m[0]=='init':
            _,name,value,phase,entry,launch,enabled=m
            # Only static map parameters and robot phase are visible to predictor.
            # No impact timing, direction, seed or amplitude is supplied.
            t=Track(name,0. if name=='push' else value,0)
            t.phase=phase;t.entry=entry;t.wet_end=entry+5
            t.hit=-999
            b=t.build()
            if normal is None and emergency is None:
                if urgent:
                    emergency=Emergency(b)
                    emergency.search(b,t,np.random.default_rng(0),blank(),blank(),0.,False)
                    if os.getenv('RT_DENSE')=='1':
                        burst=Emergency(b,H=10)
                        burst.search(b,t,np.random.default_rng(0),blank(),blank(),0.,False)
                else:
                    normal=Batch(b)
                    normal.predict(b,t,np.tile(NOM,(128,2)))
            planner=Forecaster(b,t,normal,emergency,lib,launch,enabled)
            if burst is not None:planner.burst=burst
            planner.ph.evaluate(np.tile(blank(2),(12,1,1)))
            b.p.policy(b.obs(3.7))
            send(sock,('ok',));continue
        if m[0]=='compute':
            result=planner.decide(m[1])
            sock.setblocking(False)
            send(sock,result)
            sock.setblocking(True)
