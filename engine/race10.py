"""V10 50 Hz whole-body feedback and asynchronous contact MPC."""
import argparse,os,json,time,socket,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from sensors import sense,initial
from guard_bank import Bank,Observer
from race7_worker import serve,Blind,load_state,forward
from race10_fit import run,servo,grade,ROOT
from race8 import FootEvidence
from contact import Contact
from race9 import Robust
BASE=np.load(ROOT/'race10_gains.npy')
HEAVY=np.load(ROOT/'race10_heavy.npy')
def gains(sector=None):
    base=BASE
    options=np.tile(base,(4,1))
    if sector is not None:
        options[1]=SECTORS[sector]
        options[2]=.5*(options[1]+HEAVY[sector])
        options[3]=HEAVY[sector]
    return options
SECTORS=np.load(ROOT/'race10_sectors.npy')
def phase_id(b,force):
    return int(((b.phase+b.d.time/b.p.get_total_time()+.5*(force<0))%1.)*8)
def feedback(b,p,force,age):
    a=np.zeros(27)
    servo(b.m._address,b.d._address,p.ctypes.data,force,age,a.ctypes.data)
    return a

class Search(Robust):
    def __init__(self,*args):
        super().__init__(*args)
        self.g=gains()
        self.c=Contact(self.b,self.t,12) if self.ph else None
        self.start=-999
    def slip(self,r):
        # Short first contact forecast. Subsequent cycles use GPU search.
        from guard_bank import worlds,traction
        tic=clock();b=self.b;load_state(b,r)
        lead=r['lead'];buf=r['buffer'];mu=r['mu']
        scenarios=worlds(mu,0.,True)
        prior=shift(buf,lead)
        options=np.stack([prior,traction(blank(),mu,.21,.095),
                          traction(blank(),mu,.27,-.045),blank()])
        block=np.concatenate([np.tile(buf[:lead],(4,1,1)),options[:,:8]],axis=1)
        out=self.ph.check(b,scenarios,block,lead)
        score=out[:,:,0]-.55*abs(out[:,:,1])-.15*abs(out[:,:,7])+out[:,:,3]+out[:,:,9]-20*np.isin(out[:,:,5],[1,2])
        score[0]+=.045
        k=int((.6*score.min(1)+.4*score.mean(1)).argmax())
        b.m.geom('floor').friction[0]=mu
        for i in range(lead):forward(b,self.t,buf[i],0.)
        z=dict(frame=r['frame'],target=r['frame']+lead,epoch=r['epoch'],kind='wet',start=tic,
               observed=r['observed'],request=r['request'],ready=clock(),selected=['tail','grip','grip','nominal'][k],
               cuda_ms=0.,candidates=4,checked=12,worlds=scenarios,pick=k,scores=score.tolist())
        return 'plan',z,options[k],b.d.qpos.copy()
    def decide(self,r):
        if r['kind']=='wet' and r['first']:return self.slip(r)
        if r['kind']!='balance':
            return super().decide(r)
        tic=clock();b=self.b;load_state(b,r)
        if r['first']:self.start=r['frame']
        age=r['frame']-self.start
        force=r['impulse'];lead=r['lead']
        if r['first']:self.g=gains(phase_id(b,force))
        # Dry friction estimated at the foot. No access to the plant.
        b.m.geom('floor').friction[0]=r['mu']
        current=int(r['buffer'][0,0])
        for k in range(lead):
            forward(b,self.t,feedback(b,self.g[current],force,age+k),force)
        initial=np.array([b.d._address],np.uintp)
        ctx=self.c.ctx.copy()
        prev=np.ascontiguousarray(b.prev,dtype='f')
        data=np.zeros((12,12));data[:,1]=np.repeat(np.arange(4),3)
        data[:,2]=force*np.tile([0.,1.,1.07],4)
        data[:,3]=np.tile([0,2,5],4) if force else 0
        data[:,4]=age+lead;data[:,5]=force
        h=10 if r['first'] else 30
        run(self.c,initial,ctx,prev,self.g,data,h)
        s=grade(data,h).reshape(4,3)
        score=.6*s.min(1)+.4*s.mean(1)
        score[2]+=.09;score[current]+=.09
        k=int(score.argmax())
        seq=blank();seq[:,0]=k
        z=dict(frame=r['frame'],target=r['frame']+lead,epoch=r['epoch'],kind='balance',start=tic,
               observed=r['observed'],request=r['request'],ready=clock(),selected=['centroidal','capture','soft','sustained'][k],
               cuda_ms=0.,candidates=4,checked=12,worlds=[[r['mu'],force*m,n] for m,n in [(0,0),(1,2),(1.07,5)]],
               pick=k,scores=s.tolist(),forecast=data.tolist(),age=age)
        return 'plan',z,seq,b.d.qpos.copy()

def worker(sock,urgent):serve(sock,urgent,Search)
from stride import momentum,step_reference,Vision
from rt_planner import clock,send,read,shift,blank
from track import Track,end,LENGTH,clip,mj
from contact import offsets
T=20_000_000
class Pilot:
    def __init__(self,phase,sockets,bank,variant,v0):
        self.sock=sockets;self.bank=bank;self.variant=variant
        # Clean robot instance; no plant pointers, name, surface or event clock.
        self.t=Track('push',0.,0);self.t.phase=phase;self.t.hit=-999
        self.b=b=self.t.build()
        self.obs=FootEvidence(v0,b.m.body_mass.sum());self.g=gains();self.gid=0
        self.mat=offsets(b)
        for _ in range(6):b.p.policy(b.obs(3.7))
        self.cmd,self.start_match=bank.lookup(b,'launch',blend=False)
        self.plans=[];self.pending={};self.events=[];self.epoch=0
        self.preview=None;self.preview_frame=-999;self.eye=Vision();self.mode=variant;self.cross=None;self.capture=0;self.plan_time=-999;self.air=[False,False]
        self.kind='cruise';self.cursor=0;self.sid=-1;self.active='launch'
        self.next_request=0;self.shock=-999;self.last_wet=-999
        for sock in sockets:
            sock.settimeout(60)
            send(sock,('init',phase,self.cmd[0,:6].copy(),variant))
        for sock in sockets:
            assert read(sock)[0]=='ok'
            sock.setblocking(False)

    def control(self,i,q,v,sample,observed,image):
        b,t,obs=self.b,self.t,self.obs
        b.d.qpos[:]=q;b.d.qvel[:]=v;b.d.time=.02*i
        self.L=momentum(b);self.step=[0.]*6;self.arm=0.
        old=self.eye.active
        warning=self.eye.update(image,b.d.xpos[17,2],v[0])
        hit,slip=obs.update(sample) if i else (False,False)
        # Camera primes the dry->wet search. It never changes the committed step.
        if warning and not old and not obs.wet:
            self.preview=self.bank.lookup(b,'wet',0.,0.,.24,True)[0]
            self.preview_frame=i
        if self.preview is not None and i-self.preview_frame>30:self.preview=None
        if i and sample[9]>.04 and sample[10]>120 and sample[11]>=3 and sample[8]<.35 and not obs.wet:
            obs.mu=sample[9];obs.wet=True;obs.normal=0;obs.travel=0;slip=True
        if hit:
            self.shock=i;self.gid=2
            self.g=gains(phase_id(b,obs.fy))
        interrupt=hit or (slip and i-self.shock>=68 and i-self.last_wet>=4)
        if interrupt and not hit:self.last_wet=i
        if interrupt:
            self.epoch+=1;self.cursor=0;self.next_request=i;self.sid=-1
            self.active='impact' if hit else 'wet'
            self.cmd,match=self.bank.lookup(b,self.active,obs.fy if hit else 0.,0.,obs.mu,self.variant!='nearest')
            if not hit and self.preview is not None:
                self.cmd=self.confirmed(self.cmd,i)
            self.events.append(dict(frame=i,event=self.active,observed=observed,match=match))
            for j,seq,ref in self.pending.values():self.plans[j]['outcome']='interrupted'
            self.pending.clear()
        while True:
            msg=read(self.sock[1]) or read(self.sock[0])
            if msg is None:break
            _,z,seq,ref=msg
            z['received']=clock()
            k=z['target']
            z['outcome']='interrupted' if z['epoch']!=self.epoch else 'late' if k<i else 'pending'
            self.plans.append(z)
            if z['outcome']=='pending':self.pending[k]=(len(self.plans)-1,seq,ref)
        if i in self.pending:
            j,seq,ref=self.pending.pop(i);z=self.plans[j]
            z['drift']=float(np.max(abs(q-ref)))
            if z['drift']<(.22 if z['kind'] in ('balance','wet') else .055):
                self.cmd=seq;self.cursor=0;self.sid=j;self.active=z['selected']
                if z['kind']=='balance':self.gid=z['pick']
                if z['selected']=='cross':self.step=z.get('step_target') or self.step
                z['outcome']='accepted';z['accepted']=clock()
            else:z['outcome']='drift'
        if i>=self.next_request:
            unstable=abs(q[1])>.55 or abs(v[1])>.85 or q[2]<.59 or b.upright()<.84
            recovering=i-self.shock<64
            self.kind='balance' if recovering else 'wet' if obs.wet else 'sprint' if t.metrics(b)[0]>=10.5 else 'cruise'
            urgent=self.kind in ('balance','wet')
            lead=3 if hit else 2 if interrupt else 4 if urgent else 10
            req=dict(q=q,v=v,time=b.d.time,prev=b.prev,buffer=shift(self.cmd,self.cursor),
                     frame=i,observed=observed,request=clock(),epoch=self.epoch,kind=self.kind,lead=lead,
                     impulse=float(obs.fy) if obs.struck else 0.,mu=float(obs.mu),travel=obs.travel,first=bool(interrupt))
            if recovering:req['buffer'][:,0]=self.gid
            elif self.active in ('centroidal','capture','soft','sustained','impact'):req['buffer']=blank()
            if not send(self.sock[int(urgent)],('compute',req)):
                self.plans.append(dict(kind=self.kind,frame=i,outcome='dropped'))
            self.next_request=i+(5 if urgent else 10)
        if self.cursor>=len(self.cmd):self.sid=-1;self.active='fallback'
        a=self.cmd[self.cursor] if self.cursor<len(self.cmd) else blank(1)[0]
        if i-self.shock<68:
            a=feedback(b,self.g[self.gid],obs.fy if obs.struck else 0.,i-self.shock)
            self.arm=float(a[20])
            self.capture=self.gid
        elif self.active in ('centroidal','capture','soft','sustained','impact'):
            a=blank(1)[0]
        yaw=clip(t.nav(b,a[0])+a[1],.75)
        inp=b.obs(a[0],yaw);inp[0,7]=float(2*a[2])
        b.prev=b.p.policy(inp)[0].numpy()
        ctrl=(b.p.default_joint_angles+b.p.action_scale*b.prev)[b.order]+self.mat@a[3:6]+a[6:]
        return self.adjust(ctrl,a,i),a,yaw,interrupt

    def confirmed(self,cmd,i):
        # Preserve V5's confirmed action for the first 80ms; the visual prior
        # only contributes to a short continuation if replanning is delayed.
        n=min(10,i-self.preview_frame)
        cmd[4:10]=.93*cmd[4:10]+.07*self.preview[n+4:n+10]
        return cmd

    def adjust(self,ctrl,a,i):
        return ctrl
    def record(self,applied,interrupt):
        if interrupt:self.events[-1]['applied']=applied
        if self.sid>=0 and self.cursor==0:self.plans[self.sid]['applied']=applied
        self.cursor+=1
    def drain(self):
        for sock in self.sock:
            sock.settimeout(10);send(sock,('flush',))
            while True:
                msg=read(sock)
                if msg[0]=='ok':break
                z=msg[1];z['outcome']='ended';self.plans.append(z)
        for z in self.plans:
            if z['outcome']=='pending':z['outcome']='ended'
