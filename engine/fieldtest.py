"""Wall-clock driver. Labels/terrain are outside PPO and legacy policies."""
import os,time,json,socket,sys,multiprocessing as mp
from types import SimpleNamespace
from pathlib import Path
from residual import *
from expedition import model,init,elevation,force
from sensors import sense,initial
from sole import sense as extended
from front_rgb import RoadCamera
from rt_planner import send
from track import START,end
from guard_bank import Bank
clock=time.monotonic_ns
from hybridfield import Hybrid
def trial(r,folder,mode,ref,context):
    path=folder/(r['id']+'-'+mode);path.mkdir(exist_ok=True)
    assert not (path/'result.json').exists()
    m=model(r,ref);d=init(m,ref);b=SimpleNamespace(m=m,d=d)
    v0=initial(b);q0=d.qpos.copy()
    camera=RoadCamera(r);camera.image(d)
    new=isinstance(context[0],Hybrid)
    if new:
        p=context[0];p.begin(r['phase'],context[1],context[2],v0)
    else:
        cls,sockets,bank=context
        p=cls(r['phase'],sockets,bank,'guard' if mode=='v5' else 'v10',v0)
    ticks=np.empty((350,20),np.int64);rows=[];z=np.zeros(12);rgb=[]
    start=clock();raw=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    for i in range(len(ticks)):
        obs=clock()
        image=camera.image(d) if not i%2 else None
        if image is not None:rgb.append(image)
        q=d.qpos[:28].copy();v=d.qvel[:27].copy()
        if new:
            u,a,interrupt=p.act(i,q,v,z,d.xpos[[7,13]].ravel(),obs)
        else:
            args=(i,q,v,z,obs)
            u,a,yaw,interrupt=p.control(*args) if mode=='v5' else p.control(*args,image)
        d.ctrl[:]=u
        fy=force(r,i);d.xfrc_applied[16,1]=fy
        app=clock()
        p.record(app,interrupt)
        z=(sense if mode=='v5' else extended)(b,start+20000000*i,ticks[i])
        x,y,h=d.qpos[:3]
        metrics=(x-START,y,h-elevation(r,x),1-2*(d.qpos[4]**2+d.qpos[5]**2))
        status=end(metrics)
        rows.append((d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),z.copy(),obs-start,app-start,fy,metrics,a.copy()))
        if status:break
    wall=(clock()-start)*1e-9;rw=(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)-raw)*1e-9
    p.drain()
    n=len(rows);sec=n*.02
    arrays=dict(zip('q v u sensor seen app fy metrics action'.split(),map(np.asarray,zip(*rows))))
    np.savez_compressed(path/'trace.npz',q0=q0,v0=v0,ticks=ticks[:n]-start,rgb=rgb,**arrays)
    (path/'plans.json').write_text(json.dumps(p.plans,allow_nan=False))
    res=dict(id=r['id'],mode=mode,sec=sec,wall=wall,raw=rw,start=start,rtf=sec/wall,status=status or 'timeout',
        events=p.events)
    (path/'result.tmp').write_text(json.dumps(res,allow_nan=False))
    (path/'result.tmp').rename(path/'result.json')
    print(path.name,res['status'],round(sec,2),round(res['rtf'],6),flush=True)
def main():
    folder=Path(sys.argv[1]).resolve();mode=sys.argv[2]
    cases=json.loads((folder/'cases.json').read_text())
    torch.set_num_threads(1)
    procs=[];sockets=[]
    if mode.startswith('v'):
        import guarded,race10,hybridfield
        impl=guarded if mode=='v5' else race10 if mode=='v10' else hybridfield
        for urgent in (False,True):
            a,s=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
            proc=mp.get_context('spawn').Process(target=impl.worker,args=(s,urgent),daemon=True)
            proc.start();s.close();sockets.append(a);procs.append(proc)
        bank=Bank();context=(impl.Pilot if mode in ('v5','v10') else Hybrid(mode,bank),sockets,bank)
    os.sched_setaffinity(0,{0,1})
    ref=G1()
    try:
        with torch.inference_mode():
            for r in cases:
                if not (folder/(r['id']+'-'+mode)/'result.json').exists():trial(r,folder,mode,ref,context)
    finally:
        for sock,proc in zip(sockets,procs):
            if proc.is_alive():send(sock,('quit',))
            proc.join(6)
            if proc.is_alive():proc.terminate()
if __name__=='__main__':main()
