"""Replay using actual controls only. No privileged input flows to inference."""
from expedition import *
def load(path):return json.loads(path.read_text())
from pathlib import Path
from track import START,end
import ctypes as C,json,sys,time,hashlib
fn=C.CDLL('./fieldtouch.so').integrate
fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p];fn.restype=None
def audit(c,p,b):
    a=dict(np.load(p/'trace.npz'));r=load(p/'result.json');plans=load(p/'plans.json')
    n=len(a['u']);m=model(c,b);d=init(m,b)
    assert np.array_equal(a['q0'],d.qpos) and abs(r['sec']-n*.02)<1e-6
    assert all(np.isfinite(x).all() for x in a.values())
    assert (np.diff(a['ticks'].flatten())>0).all() and (a['app']>=a['seen']).all()
    assert (a['seen']>=np.arange(n)*20000000).all()
    # Do not mix WSL RAW clock compliance with mechanical trajectory reproduction.
    # Report the original 20 ms clock test on each row, including all failing rows.
    assert abs(float(a['ticks'][-1,-1])/1e9-r['wall'])<.02 and r['raw']>0 and r['wall']>0
    tr=np.empty((20*n,11));error=0.
    ice=m.geom('strip1').id if c['wet'] else -1
    for i,u in enumerate(a['u']):
        f=force(c,i);assert f==a['fy'][i]
        d.ctrl[:]=u;d.xfrc_applied[16,1]=f
        fn(m._address,d._address,ice,tr[i*20:].ctypes.data)
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d);mj.mj_subtreeVel(m,d)
        error=max(error,float(max(abs(d.qpos-a['q'][i]))),float(max(abs(d.qvel-a['v'][i]))),float(abs(d.subtree_linvel[1,1]-a['sensor'][i,1])))
        x,y,h=d.qpos[:3]
        status=end((x-START,y,h-elevation(c,x),1-2*(d.qpos[4]**2+d.qpos[5]**2)))
        assert status==('' if i<n-1 else r['status'])
    assert error<1e-8,(p,error)
    landing=[]
    for leg in [0,1]:
        last=-200
        for k in np.nonzero((tr[:,leg]>35)&(np.r_[0,tr[:-1,leg]]<=35))[0]:
            if k<45 or k-last<130 or np.max(tr[k-45:k,leg])>15:continue
            last=int(k);q=tr[k]
            landing.append(dict(ms=last+1,foot='LR'[leg],x=q[3+leg*3],y=q[4+leg*3],cross=bool(q[5]<q[8]-.015 and q[5+3*leg]*(1-2*leg)<-.015)))
    landing.sort(key=lambda x:x['ms'])
    wet=np.flatnonzero(tr[:,2]>20)
    events=[];issues=[]
    def ms(t):return (t-r['start'])/1e6
    def react(kind,t0,label):
        choices=[x for x in plans if x['kind']==kind and x['outcome']=='accepted' and ms(x['observed'])>=t0 and ms(x['observed'])<t0+1200]
        lag=ms(choices[0]['applied'])-t0 if choices else None
        first=next((ms(x['applied'])-t0 for x in r['events'] if x['event']==('impact' if kind=='balance' else 'wet') and t0<=ms(x['observed'])<t0+1200),None)
        events.append(dict(event=label,at=t0,plan=lag,interrupt=first))
    pulses=[]
    for j,(k,w,f) in enumerate(c['pulses']):
        if k>=n:issues.append('push'+str(j));continue
        react('balance',a['app'][k]/1e6,'push'+str(j))
        feet=[]
        for e in landing:
            if k*20<e['ms']<=k*20+1200 and (not feet or feet[-1]!=e['foot']):feet.append(e['foot'])
        sample=dict(width=w*20,force=f,steps=len(feet))
        for ms2 in (0,200,400,600,800):
            ii=k+w-1+ms2//20
            sample['vy'+str(ms2)]=float(a['sensor'][ii,1]) if ii<n else None
        pulses.append(sample)
    if len(wet):react('wet',a['ticks'].ravel()[wet[0]]/1e6,'wet')
    elif c['wet']:issues.append('wet')
    path=p/'trace.npz'
    return dict(n=n,error=error,sha=hashlib.sha256(path.read_bytes()).hexdigest(),events=events,unreached=issues,contacts=landing,pulses=pulses,
        delta=float(np.mean(abs(a['action'][:,13:34]))) if int(r['mode'][1:])>=11 else None,
        gap=float(np.diff(a['ticks'].ravel()).max()/1e6),jitter=float((a['ticks'].ravel()/1e6-np.arange(1,n*20+1)).max()))
