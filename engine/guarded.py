"""V5 G1. Plant truth remains in the harness; Pilot and both workers see only
phase, public robot state, COM velocity and virtual foot measurements.
"""
import argparse,os,json,time,socket,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from sensors import sense,initial
from guard_bank import Bank,Observer
from guard_worker import worker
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
        self.kind='cruise';self.cursor=0;self.sid=-1;self.active='launch'
        self.next_request=0;self.shock=-999
        for sock in sockets:
            sock.settimeout(60)
            send(sock,('init',phase,self.cmd[0,:6].copy(),variant))
        for sock in sockets:
            assert read(sock)[0]=='ok'
            sock.setblocking(False)

    def control(self,i,q,v,sample,observed):
        b,t,obs=self.b,self.t,self.obs
        b.d.qpos[:]=q;b.d.qvel[:]=v;b.d.time=.02*i
        hit,slip=obs.update(sample) if i else (False,False)
        if hit:self.shock=i
        interrupt=hit or (slip and i-self.shock>=65)
        if interrupt:
            self.epoch+=1;self.cursor=0;self.next_request=i;self.sid=-1
            self.active='impact' if hit else 'wet'
            self.cmd,match=self.bank.lookup(b,self.active,obs.fy if hit else 0.,0.,obs.mu,self.variant!='nearest')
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
        return ctrl,a,yaw,interrupt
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

def plant(r):
    t=Track(r['name'],r['value'],r['seed'])
    t.phase=r['phase'];t.entry=r['entry'];t.wet_end=t.entry+r['length'];t.hit=r['hit']
    return t
def force_at(r,i):
    return r['value'] if r['name']=='push' and r['hit']<=i<r['hit']+r['width'] else 0.

def trial(case,variant,folder,sockets,bank):
    path=folder/f"{case['name']}-{case['seed']}-{variant}"
    if (path/'result.json').exists():raise FileExistsError(path)
    path.mkdir(parents=True,exist_ok=True)
    t=plant(case);b=t.build();q0=b.d.qpos.copy();v0=initial(b)
    pilot=Pilot(t.phase,sockets,bank,variant,v0)
    rows=[];samples=[];sensor=np.zeros(9);ticks=np.empty((500,20),np.int64)
    start=clock();raw_start=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    for i in range(500):
        observed=clock()
        ctrl,a,yaw,interrupt=pilot.control(i,b.d.qpos.copy(),b.d.qvel.copy(),sensor,observed)
        force=force_at(case,i)
        b.d.ctrl[:]=ctrl;b.d.xfrc_applied[16,1]=force
        applied=clock();pilot.record(applied,interrupt)
        sensor=sense(b,start+i*T,ticks[i])
        m=t.metrics(b)
        samples.append(sensor)
        rows.append([*m,a[0],yaw,force,*b.d.qpos,*b.d.qvel,*ctrl,*a[1:],pilot.sid,pilot.cursor-1,
                    observed-start,applied-start,pilot.obs.fx if i else 0,pilot.obs.fy,pilot.obs.mu,pilot.obs.wet])
        status=end(m)
        if status:break
    finish=clock();raw_wall=(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)-raw_start)/1e9
    pilot.drain()
    a=np.array(rows);n=len(a);assert a.shape==(n,117)
    sec=n*.02;wall=(finish-start)/1e9
    np.savez_compressed(path/'motion.npz',q0=q0,qpos=a[:,7:35],qvel=a[:,35:62],ctrl=a[:,62:83],
        s=a[:,0],cross=a[:,1],height=a[:,2],up=a[:,3],cmd=a[:,4],yaw=a[:,5],force=a[:,6],
        turn=a[:,83],side=a[:,84],pitch=a[:,85],roll=a[:,86],flex=a[:,87],residual=a[:,88:109],
        plan_id=a[:,109].astype(int),cursor=a[:,110].astype(int),seen=a[:,111],applied=a[:,112],ticks=ticks[:n]-start,
        fx_est=a[:,113],fy_est=a[:,114],mu_est=a[:,115],wet_est=a[:,116],sensors=samples,v0=v0)
    result=dict(**vars(t),width=case['width'],length=case['length'],mode=variant,path=path.name,status=status or 'timeout',
               sec=sec,wall=wall,raw_wall=raw_wall,rtf=sec/wall,start=start,events=pilot.events,
               distance=m[0],speed=min(LENGTH,m[0])/sec,peak_error=float(abs(a[:,1]).max()))
    (path/'plans.json').write_text(json.dumps(pilot.plans,allow_nan=False))
    (path/'result.json').write_text(json.dumps(result,allow_nan=False))
    print(path.name,status,round(sec,2),round(result['rtf'],5),[(x['frame'],x['event']) for x in pilot.events],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cases');p.add_argument('folder');p.add_argument('variants',nargs='+',choices=['guard'])
    args=p.parse_args()
    torch.set_num_threads(1)
    sockets=[];procs=[]
    for urgent in (False,True):
        a,s=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
        proc=mp.get_context('spawn').Process(target=worker,args=(s,urgent),daemon=True)
        proc.start();s.close();sockets.append(a);procs.append(proc)
    os.sched_setaffinity(0,{0,1})
    bank=Bank()
    try:
        with torch.inference_mode():
            for i,case in enumerate(json.loads(Path(args.cases).read_text())):
                variants=args.variants
                j=i%len(variants)
                for variant in variants[j:]+variants[:j]:
                    trial(case,variant,Path(args.folder),sockets,bank)
    finally:
        for sock,proc in zip(sockets,procs):
            if proc.is_alive():send(sock,('quit',))
            proc.join(5)
            if proc.is_alive():proc.terminate()
if __name__=='__main__':main()
