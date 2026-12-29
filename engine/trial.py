"""Paired, no-training experiments. All policies receive the same known map.
Neither predictor sees future external force commands.
"""
import json,sys,time
from pathlib import Path
import torch
from track import Track, NAMES, START, LENGTH, WIDTH, np, mj, end, advance
from forecast import Forecast
SPEEDS=[3.7,3.25,2.8,2.35,1.9]
LEVELS=dict(bend=[5.9,5.,4.2],wet=[.27,.21,.14],slope=[6.,9.,12.],push=[280.,420.,560.])
MODES=['fast','physics','learned','hybrid','adaptive','extended']
H=20  # learned rollout at 50 Hz
P=35  # physics rollout
EVERY=10
def cases():
    for name in NAMES:
        for i,value in enumerate(LEVELS[name]):
            for rep in range(2):
                seed=301+i*2+rep
                yield Track(name,value*(-1 if rep and name=='push' else 1),seed)

def predict(b,t,wm,speeds):
    # Autoregressive, including its own policy inputs. No MuJoCo future states.
    n=len(speeds)
    s=np.tile(wm.state(b),(n,1))
    s[:,2]-=t.height(b.d.qpos[0])
    prev=np.tile(b.prev,(n,1))
    ids=np.array(wm.j)[np.argsort(b.order)]
    yaw=np.array([t.nav(b,v) for v in speeds])
    cmd=2*np.column_stack([speeds,np.zeros(n),yaw])
    trace=[]
    for k in range(H):
        w,x,y,z=s[:,3:7].T
        g=np.column_stack([2*(w*y-z*x),-2*(z*y+w*x),1-2*(w*w+z*z)])
        phase=2*np.pi*(b.phase+(b.d.time+.02*k)/b.p.get_total_time())
        obs=np.column_stack([s[:,39:42],g,cmd,s[:,7+ids]-b.p.default_joint_angles,
                             s[:,42+ids]*.05,prev,np.full(n,np.sin(phase)),np.full(n,np.cos(phase))])
        prev=b.p.policy(torch.from_numpy(obs.astype('f'))).numpy()
        ctrl=(prev*b.p.action_scale+b.p.default_joint_angles)[:,b.order]
        s=wm.predict(s,ctrl,[t.friction(x) for x in s[:,0]])
        up=1-2*np.sum(s[:,4:6]**2,axis=1)
        trace.append(np.column_stack([s[:,2],up,s[:,0],s[:,1]]))
    return np.array(trace)

def physical(b,t,speeds):
    worlds=[b.clone() for _ in speeds]
    trace=[]
    for k in range(P):
        actions=b.p.policy(torch.cat([w.obs(v,t.nav(w,v)) for w,v in zip(worlds,speeds)])).numpy()
        for w,a in zip(worlds,actions):
            w.d.xfrc_applied[:]=0.
            w.step(a)
        trace.append([t.metrics(w) for w in worlds])
    return np.array(trace)

def plan(b,t,wm,mode,prev):
    tic=time.perf_counter()
    speeds=SPEEDS if mode!='fast' else SPEEDS[:1]
    s,e,_,_=t.metrics(b)
    v=np.array(speeds)
    # Shared route prior: yaw-rate saturation on the turn.
    cap=3.7
    if t.radius and t.entry-2.6<s<t.entry+t.angle*t.radius-.5:
        cap=min(3.7,.67*t.radius)
    route=2.0*np.maximum(0.,v-cap)
    r={'v':speeds,'t':round(b.d.time,4),'cap':cap}
    if mode not in ('physics','extended'):
        y=predict(b,t,wm,speeds)
        z,u=y[:,:,:2].min(0).T
        warn=(z<.55)|(u<.72)
        risk=np.maximum(0,.66-z)*6+np.maximum(0,.92-u)*3
        r.update(wm_z=z.tolist(),wm_up=u.tolist(),warn=warn.tolist(),
                 wm_height_100=y[4,:,0].tolist(),wm_risk=risk.tolist())
    if mode in ('adaptive','extended'):
        return extended(b,t,prev,r,tic)
    if mode in ('physics','hybrid'):
        x=physical(b,t,speeds)
        z,u=x[:,:,2:].min(0).T
        err=np.max(abs(x[:,:,1]),axis=0)
        fall=(z<.42)|(u<.48)
        score=x[-1,:,0]-s-.42*err-3*np.maximum(0,err-.60)-route
        score-=5*np.maximum(0,.64-z)+4*np.maximum(0,.87-u)+80*fall+35*(err>WIDTH)
        r.update(phys_warn=fall.tolist(),phys_z=z.tolist(),phys_up=u.tolist(),
                 phys_err=err.tolist(),phys_progress=(x[-1,:,0]-s).tolist())
    else:
        score=.7*v-route
    score-=.045*abs(v-prev)
    r['without_wm']=float(v[np.argmax(score)])
    if mode in ('hybrid','learned'):
        score-=risk+1.2*warn
    chosen=int(np.argmax(score))
    r.update(index=chosen,cmd=speeds[chosen],scores=score.tolist(),ms=1e3*(time.perf_counter()-tic))
    return r

def extended(b,t,prev,r,tic):
    # Extra engineering variant. The horizon can extend beyond the first contact.
    # No scheduled impact times or force magnitude are provided to these clones.
    s,e,_,_=t.metrics(b)
    urgent='wm_up' in r and (min(r['wm_up'])<.7 or min(r['wm_z'])<.42)
    near=t.name in ('wet','slope') and t.entry-2.7<s<t.entry+3.0
    horizon=68 if urgent or near else 38
    v=np.array(SPEEDS)
    tests=[(x,x) for x in v]+[(x,3.7) for x in v[1:]]
    worlds=[b.clone() for _ in tests]
    valid=np.ones(len(worlds),bool)
    lows=np.full(len(worlds),1.)
    tilts=lows.copy()
    peak=np.zeros(len(tests))
    steps=np.full(len(tests),horizon)
    pos=np.full(len(tests),s)
    for k in range(horizon):
        vs=[pair[int(k>=10)] for pair in tests]
        a=b.p.policy(torch.cat([w.obs(speed,t.nav(w,speed)) for w,speed in zip(worlds,vs)])).numpy()
        for j,w in enumerate(worlds):
            if not valid[j]:continue
            w.d.xfrc_applied[:]=0
            w.step(a[j])
            m=t.metrics(w)
            pos[j]=min(LENGTH,m[0]);peak[j]=max(peak[j],abs(m[1]))
            lows[j]=min(lows[j],m[2]);tilts[j]=min(tilts[j],m[3])
            if end(m):
                steps[j]=k+1;valid[j]=False
    fail=(lows<.42)|(tilts<.48)|(peak>WIDTH)
    score=pos-s+np.where(~fail,(horizon-steps)*.02*3.7,steps*.015)
    score-=100*fail+.22*peak+4*np.maximum(0,peak-.88)
    score-=2*np.maximum(0,.58-lows)+2*np.maximum(0,.8-tilts)
    score-=.015*np.abs(np.array([x for x,y in tests])-prev)
    if t.radius and t.entry-2.2<s<t.entry+t.radius*t.angle-.7:
        score-=np.maximum(0,np.array([x for x,y in tests])-.72*t.radius)*.55
    before=int(score.argmax())
    # Mark a neural forecast as unsafe only when the physical branch is also marginal.
    for j,(x,_) in enumerate(tests):
        i=SPEEDS.index(x)
        if 'wm_up' in r and (r['wm_up'][i]<.7 or r['wm_z'][i]<.42):
            score[j]-=.32 if (lows[j]<.63 or tilts[j]<.83) else 0.
    best=int(score.argmax())
    r.update(cmd=float(tests[best][0]),index=SPEEDS.index(tests[best][0]),without_wm=float(tests[before][0]),
             horizon=horizon,urgent=urgent,tests=tests,scores=score.tolist(),predicted_failure=fail.tolist(),
             ms=1000*(time.perf_counter()-tic))
    return r

@torch.inference_mode()
def trial(t,b,wm,mode,folder):
    out=folder/f'{t.name}-{t.seed}-{mode}'
    out.mkdir(parents=True,exist_ok=True)
    b.reset(t.phase)
    hist=[];decisions=[];v=3.7;status=''
    x0=b.d.qpos.copy()
    ice_contacts=[]
    tic=time.perf_counter()
    for i in range(500):
        if i%EVERY==0:
            p=plan(b,t,wm,mode,v);decisions.append(p);v=p['cmd']
        force=t.force(i)
        yaw=advance(b,t,v,force)
        m=t.metrics(b)
        status=end(m)
        if t.name=='wet':
            gid=b.m.geom('ice').id
            ice_contacts.extend(float(c.friction[0]) for c in b.d.contact if gid in c.geom)
        hist.append([*m,v,yaw,force,*b.d.qpos,*b.d.qvel])
        if status:break
    wall=time.perf_counter()-tic
    arr=np.array(hist)
    sec=len(hist)*.02
    np.savez_compressed(out/'motion.npz',q0=x0,qpos=arr[:,7:35],qvel=arr[:,35:],
        s=arr[:,0],cross=arr[:,1],height=arr[:,2],up=arr[:,3],cmd=arr[:,4],yaw=arr[:,5],force=arr[:,6])
    (out/'plans.json').write_text(json.dumps(decisions,allow_nan=False))
    row=dict(**vars(t),mode=mode,status=status or 'timeout',sec=sec,
        distance=m[0],speed=min(m[0],LENGTH)/sec,peak_error=float(abs(arr[:,1]).max()),
        min_height=float(arr[:,2].min()),min_up=float(arr[:,3].min()),wall=wall,
        slowed=int(sum(p['cmd']<3.7 for p in decisions)),
        wm_changed=sum(p['cmd']!=p['without_wm'] for p in decisions),
        ice_mu=min(ice_contacts,default=None),path=out.name)
    (out/'result.json').write_text(json.dumps(row,allow_nan=False))
    print(out.name,row['status'],round(sec,2),row['slowed'],row['wm_changed'],round(wall,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    folder=Path(sys.argv[1])
    wm=None
    print(torch.cuda.get_device_name(0),flush=True)
    for t in cases():
        if t.name not in sys.argv[2]:continue
        b=t.build()
        if wm is None and set(sys.argv[3].split(','))-{'physics','extended'}:wm=Forecast(b)
        for mode in MODES:
            if mode in sys.argv[3].split(','):trial(t,b,wm,mode,folder)
