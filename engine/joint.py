"""Simulation only. Receding horizon G1 controller with GPU proposals and contact verification."""
import json,time,sys
from pathlib import Path
from joint_baseline import bench_cases
from track import end, START, LENGTH, np, mj
from contact import Contact,apply
from batched import Batch,torch

NOM=np.array([3.7,0.,0.,0.,0.,0.])
class Planner:
    def __init__(self,t,b,sim):
        self.track=t
        self.b=b
        self.sim=sim
        self.phys=Contact(b,t,12)
        self.last=NOM.copy()
        self.rng=np.random.default_rng(5823)
        self.hit_age=0
        self.hold=0

    def propose(self,impact):
        t,b=self.track,self.b
        s,e,h,u=t.metrics(b)
        n=self.sim.N if self.sim is not None else 128
        a=self.rng.uniform([-1,-1,-1,-1,-1,-1],[1,1,1,1,1,1],(n,6))
        a[:,0]=3.7-1.8*a[:,0]**2
        a[:,1:]*=[.48,.55,.13,.11,.13]
        a[1::2,0]=3.7
        seeds=[NOM,self.last]
        follow=NOM.copy()
        H=27
        if self.hold>0:
            H=44
            sign=1 if (impact or b.d.qvel[1])>0 else -1
            a[:,1:]*=[1.5,1.35,2.8,3.5,2.6]
            seeds+=[[3.6,-.68*sign,-.62*sign,p,r*sign,k] for p,r,k in
                   [(.35,.33,-.12),(.44,.09,.34),(.38,.19,.04),(.26,.36,-.22),(.18,-.15,.1),(.3,.1,.15)]]
            seeds+=[[2.9,-.7*sign,-.7*sign,.43,.16*sign,.27],[3.7,-.6*sign,-.7*sign,0,0,0]]
            if impact:
                follow=np.array([3.6,-.6*sign,-.55*sign,.25,.14*sign,.02])
            else:
                seeds[2:6]=[[3.7,-.25*sign,-.25*sign,p,r*sign,k] for p,r,k in
                            [(-.2,0,0),(-.35,0,.1),(.1,.05,0),(.25,.14,.02)]]
        elif t.pitch and s>t.entry-2.7:
            H=43
            a[:,3:]*=[2.,1.55,1.65]
            a[:,3]-=.08
            seeds+=[[3.7,0,0,p,0,k] for p,k in [(-.1,0),(-.21,0),(-.3,.12),(.12,0),(0,.2)]]
            seeds+=[[2.3,0,0,-.2,0,.2],[3.25,0,0,-.14,0,.12]]
        elif t.name=='wet' and t.entry-2.7<s<t.wet_end+.2:
            H=60
            seeds+=[[v,0.,0.,0.,0.,0.] for v in [3.25,2.8,2.35,1.9]]
        elif t.radius and t.entry-3<s<t.entry+t.radius*t.angle+.3:
            H=48
            cap=min(3.7,.68*t.radius)
            follow[0]=cap
            a[:,0]=np.clip(a[:,0],1.9,min(3.7,cap+.7))
            seeds+=[[cap,0,0,0,0,0],[cap,.15,.25,0,0,0],[3.7,.2,.45,0,.04,0],
                    [3.25,.1,.32,0,0,0],[2.35,0,0,0,0,0]]
        else:
            seeds+=[[3.7,0,-.25,0,0,0],[3.7,-.12,0,0,0,0]]
        a[:len(seeds)]=seeds
        actions=np.c_[a,np.tile(follow,(n,1))]
        actions[::4,6:]=a[::4]
        actions[:len(seeds),6:]=follow
        if t.name=='wet' and H==60:
            actions[6:10,:6]=a[2:6]
            actions[6:10,6:]=a[2:6]
            seeds+=list(a[2:6])
        return actions,len(seeds),H

    def plan(self):
        start=time.perf_counter()
        b,t=self.b,self.track
        s,e,z,up=t.metrics(b)
        impact=b.d.xfrc_applied[b.m.body('torso_link').id,1]
        if impact:self.hold=5
        actions,protected,H=self.propose(impact)
        if self.sim is not None:
            y=self.sim.predict(b,t,actions)
            low=y[:,:,0].min(1);tilt=y[:,:,1].min(1)
            warning=(low<.42)|(tilt<.70)
            dx=y[:,-1,2]-b.d.qpos[0]
            dy=y[:,-1,3]-b.d.qpos[1]
            theta=t.pose(*b.d.qpos[:2])[2]
            lateral=dy*np.cos(theta)-dx*np.sin(theta)+e
            neural=dx*np.cos(theta)+dy*np.sin(theta)-.5*abs(lateral)
            neural-=4*np.maximum(.6-low,0)+3*np.maximum(.88-tilt,0)
            neural-=.3*warning
            neural-=.12*np.sum(actions[:,3:6]**2,1)
        else:
            # Matched-budget ablation. Take the first random samples in generation order.
            neural=-np.arange(len(actions))
            warning=np.zeros(len(actions),bool)
            low=tilt=np.full(len(actions),None)
        ids=list(range(protected))
        wide=getattr(self,'grip',False) and H==60
        if wide:
            ids+=list(range(protected,protected+6))
            H=68
        # Retain a diverse shortlist including one continuation and nominal actions.
        rank=np.argsort(-neural)
        for j in rank:
            if len(ids)==(24 if wide else 12):break
            if j not in ids:ids.append(int(j))
        self.phys.ctx[-1]=4 if impact else 0  # 80 ms persistence estimate after first measurement
        r=self.phys.run(actions[ids],H)
        a=actions[ids,:6]
        s1,e1,minimum,cosine,peak,status,steps,vy,integral,last_z=r.T
        fail=(status==1)|(status==2)
        score=s1-s+np.where(status==3,(H-steps)*.074,0.)
        score-=100*fail+fail*(H-steps)*.11
        score-=.13*peak+.16*abs(e1)+3.5*np.maximum(0,peak-.78)
        score-=3*np.maximum(.605-minimum,0)+3.2*np.maximum(.83-cosine,0)+.06*integral
        if wide:
            score-=3*np.maximum(.65-minimum,0)+2*np.maximum(.91-cosine,0)+.13*integral
        score-=.012*abs(a[:,0]-self.last[0])+.018*np.sum(a[:,1:3]**2,1)+.55*np.sum(a[:,3:6]**2,1)
        if self.hold:
            score-=.25*abs(vy)+.28*abs(e1)+4*np.maximum(.84-cosine,0)
        elif t.name=='push':
            score-=.30*abs(e1)+.22*abs(vy)
        if t.radius and t.entry-2.4<s<t.entry+t.radius*t.angle-.4:
            score-=.85*np.maximum(a[:,0]-.69*t.radius,0)
        if t.radius and t.entry-2<s<t.entry+t.radius*t.angle-.45:
            score-=.35*np.maximum(a[:,0]-.73*t.radius,0)
        score-=.10*(warning[ids] & ((minimum<.62)|(cosine<.84)))
        k=int(np.argmax(score))
        self.last=a[k].copy()
        self.hold=max(0,self.hold-1)
        return dict(t=round(b.d.time,4),cmd=float(self.last[0]),action=self.last.tolist(),
                    ids=ids,index=k,seed_count=protected,from_gpu=bool(self.sim is not None and k>=protected),warn=warning[ids].tolist(),
                    wm_min_height=low[ids].tolist(),wm_min_up=tilt[ids].tolist(),horizon=H,
                    contact=r.tolist(),scores=score.tolist(),controls=actions[ids].tolist(),
                    cuda_ms=self.sim.ms if self.sim is not None else 0,ms=1000*(time.perf_counter()-start))

def race(t,b,sim,folder,mode='joint'):
    out=folder/f'{t.name}-{t.seed}-{mode}'
    out.mkdir(parents=True,exist_ok=True)
    b.reset(t.phase)
    planner=Planner(t,b,sim)
    planner.grip=mode=='grip'
    init=b.d.qpos.copy()
    plans=[];trace=[];status='';contact_mu=[];tic=time.perf_counter()
    next_tick=0;last_force=0
    for i in range(500):
        observed=b.d.xfrc_applied[b.m.body('torso_link').id,1]
        if i>=next_tick or (observed!=0 and last_force==0):
            p=planner.plan();plans.append(p)
            next_tick=i+10
        last_force=observed
        force=t.force(i)
        a=planner.last
        yaw=apply(b,t,a,force)
        m=t.metrics(b);status=end(m)
        if t.name=='wet':
            gid=b.m.geom('ice').id
            contact_mu.extend(float(c.friction[0]) for c in b.d.contact if gid in c.geom)
        trace.append([*m,a[0],yaw,force,*b.d.qpos,*b.d.qvel,*a[1:],len(plans)-1,*b.d.ctrl])
        if status:break
    wall=time.perf_counter()-tic
    arr=np.asarray(trace);sec=.02*len(trace)
    np.savez_compressed(out/'motion.npz',q0=init,qpos=arr[:,7:35],qvel=arr[:,35:62],
        s=arr[:,0],cross=arr[:,1],height=arr[:,2],up=arr[:,3],cmd=arr[:,4],yaw=arr[:,5],force=arr[:,6],
        turn=arr[:,62],side=arr[:,63],pitch=arr[:,64],roll=arr[:,65],flex=arr[:,66],
        plan_id=arr[:,67].astype(int),ctrl=arr[:,68:])
    row=dict(**vars(t),mode=mode,status=status or 'timeout',sec=sec,
        distance=m[0],speed=min(m[0],LENGTH)/sec,peak_error=float(abs(arr[:,1]).max()),
        min_height=float(arr[:,2].min()),min_up=float(arr[:,3].min()),wall=wall,
        slowed=sum(p['cmd']<3.7 for p in plans),gpu_selected=sum(p['from_gpu'] for p in plans),
        ice_mu=min(contact_mu,default=None),path=out.name)
    (out/'plans.json').write_text(json.dumps(plans,allow_nan=False))
    (out/'result.json').write_text(json.dumps(row,allow_nan=False))
    print(out.name,row['status'],round(sec,2),round(row['peak_error'],2),row['gpu_selected'],round(wall,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    folder=Path(sys.argv[1])
    with torch.inference_mode():
        sim=None
        for t in bench_cases():
            if len(sys.argv)>2 and sys.argv[2]!='control' and t.name not in sys.argv[2]:continue
            if len(sys.argv)>3 and t.seed not in map(int,sys.argv[3:]):continue
            b=t.build()
            if sys.argv[2:3]==['control']:
                race(t,b,None,folder,'control')
                continue
            if sim is None:
                sim=Batch(b)
                sim.predict(b,t,np.tile(NOM,(sim.N,2)))
                print(torch.cuda.get_device_name(),sim.N,sim.H,flush=True)
            race(t,b,sim,folder)
