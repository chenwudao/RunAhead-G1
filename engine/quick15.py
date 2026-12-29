"""V15 only. Short prefix under observation drift; retain the original pose gate."""
from guarded import *
from guard_worker import worlds,forward,load_state
from hybridfield import Planner
class Short(Pilot):
    def control(self,i,q,v,sample,observed):
        b,t,obs=self.b,self.t,self.obs
        b.d.qpos[:]=q;b.d.qvel[:]=v;b.d.time=.02*i
        # Estimate the local support plane via virtual load cells and nominal sole geometry.
        if i==0:
            self.origin=0.;self.last_slip=-100
            self.sole_ids=np.flatnonzero(np.isin(b.m.geom_bodyid,[7,13])&(b.m.geom_contype>0))
        if i and sample[5]>75:
            mj.mj_kinematics(b.m,b.d)
            candidates=[]
            for leg in (7,13):
                points=b.m.geom_pos[self.sole_ids[b.m.geom_bodyid[self.sole_ids]==leg]]
                candidates.append(b.d.xpos[leg,2]+(points@b.d.xmat[leg].reshape(3,3)[2]).min()-.005)
            ground=min(candidates)
            if abs(ground)<.014:ground=0.
            self.origin+=float(np.clip(.82*(ground-self.origin),-.09,.09))
        q=q.copy();q[2]-=self.origin;b.d.qpos[2]=q[2]
        hit,slip=obs.update(sample) if i else (False,False)
        if hit:self.shock=i
        interrupt=hit or (slip and i-self.last_slip>=4)
        if interrupt and not hit:self.last_slip=i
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
            if interrupt and not hit:self.kind='wet'
            urgent=self.kind in ('balance','wet')
            lead=2 if interrupt else 4 if urgent else 10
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

original=Planner.decide
def decide(self,r):
    if r['kind']!='balance' or not r['first']:return original(self,r)
    tic=clock();b=self.b;load_state(b,r)
    lead=r['lead'];cmd=r['buffer'];force=r['impulse'];mu=r['mu']
    tail=shift(cmd,lead);side=np.sign(force)
    options=np.stack([tail,tail,tail,blank()])
    options[1,:10,1:3]=-.64*side
    options[1,:8,3:6]=[.26,.19*side,.02]
    if mu<.38:
        options[3]=tail
        options[3,:6,1:3]*=.5
        options[3,:6,5]+=.04
    options[2,:8,0]=np.maximum(2.45,options[2,:8,0]-.45)
    options[2,:8,1:3]=-.38*side
    block=np.concatenate([np.tile(cmd[:lead],(4,1,1)),options[:,:7]],axis=1)
    scenarios=worlds(mu,force,True)
    out=self.ph.check(b,scenarios,block,lead)
    edge=np.abs(out[:,:,1]+.24*out[:,:,7])
    scores=out[:,:,0]-.55*edge+out[:,:,3]+out[:,:,9]-40*np.isin(out[:,:,5],[1,2])
    scores[0]+=.065
    j=int((.4*scores.mean(1)+.6*scores.min(1)).argmax())
    b.m.geom('floor').friction[0]=mu
    for i in range(lead):forward(b,self.t,cmd[i],force)
    z=dict(frame=r['frame'],target=r['frame']+lead,epoch=r['epoch'],kind='balance',start=tic,
           observed=r['observed'],request=r['request'],ready=clock(),selected=['tail','brace','brake','nominal'][j],
           cuda_ms=0.,candidates=4,checked=12,worlds=scenarios,pick=j,scores=scores.tolist())
    return 'plan',z,options[j],b.d.qpos.copy()
def install():
    Pilot.control=Short.control
    Planner.decide=decide
