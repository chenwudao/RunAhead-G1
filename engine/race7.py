"""V5 G1. Plant truth remains in the harness; Pilot and both workers see only
phase, public robot state, COM velocity and virtual foot measurements.
"""
import argparse,os,json,time,socket,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from sensors import sense,initial
from guard_bank import Bank,Observer
from race7_worker import worker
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
        self.obs=Observer(v0,b.m.body_mass.sum())
        self.mat=offsets(b)
        for _ in range(6):b.p.policy(b.obs(3.7))
        self.cmd,self.start_match=bank.lookup(b,'launch',blend=False)
        self.plans=[];self.pending={};self.events=[];self.epoch=0
        self.preview=None;self.preview_frame=-999;self.eye=Vision();self.mode=variant;self.cross=None;self.capture=0;self.plan_time=-999;self.air=[False,False]
        self.kind='cruise';self.cursor=0;self.sid=-1;self.active='launch'
        self.next_request=0;self.shock=-999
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
        if hit:self.shock=i
        interrupt=hit or (slip and i-self.shock>=65)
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
                if z['selected']=='cross':self.step=z.get('step_target') or self.step
                z['outcome']='accepted';z['accepted']=clock()
            else:z['outcome']='drift'
        if i>=self.next_request:
            unstable=abs(q[1])>.55 or abs(v[1])>.85 or q[2]<.59 or b.upright()<.84
            recovering=i-self.shock<65 or (i-self.shock<115 and unstable)
            self.kind='balance' if recovering else 'wet' if obs.wet else 'sprint' if t.metrics(b)[0]>=10.5 else 'cruise'
            urgent=self.kind in ('balance','wet')
            lead=3 if interrupt else 4 if urgent else 10
            req=dict(q=q,v=v,time=b.d.time,prev=b.prev,buffer=shift(self.cmd,self.cursor),
                     frame=i,observed=observed,request=clock(),epoch=self.epoch,kind=self.kind,lead=lead,
                     impulse=float(obs.fy) if obs.struck else 0.,mu=float(obs.mu),travel=obs.travel,first=bool(interrupt))
            if not send(self.sock[int(urgent)],('compute',req)):
                self.plans.append(dict(kind=self.kind,frame=i,outcome='dropped'))
            self.next_request=i+(5 if urgent else 10)
        if self.cursor>=len(self.cmd):self.sid=-1;self.active='fallback'
        a=self.cmd[self.cursor] if self.cursor<len(self.cmd) else blank(1)[0]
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
