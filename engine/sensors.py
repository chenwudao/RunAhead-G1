import ctypes as C
from runner import ROOT,np,mj
pace=C.CDLL(str(ROOT/'sense_clock.so')).paced
pace.argtypes=[C.c_void_p,C.c_void_p,C.c_int64,C.c_void_p,C.c_void_p]
pace.restype=None
def sense(b,deadline=0,ticks=None):
    v=np.empty(9)
    pace(b.m._address,b.d._address,deadline,None if ticks is None else ticks.ctypes.data,v.ctypes.data)
    return v

def initial(b):
    mj.mj_subtreeVel(b.m,b.d)
    return b.d.subtree_linvel[1,:2].copy()

if __name__=='__main__':
    import json
    from track import Track
    for name in ['wet-2002-dense','push-2002-dense','wet-305-surface']:
        folder=ROOT/'realtime_v4'/name
        r=json.loads((folder/'result.json').read_text());t=Track(r['name'],r['value'],r['seed'])
        b=t.build();last=initial(b)
        a=np.load(folder/'motion.npz')
        for i,ctrl in enumerate(a['ctrl']):
            b.d.ctrl[:]=ctrl;b.d.xfrc_applied[16,1]=t.force(i)
            v=sense(b);est=(v[:2]-last)*b.m.body_mass.sum()/.02-v[3:5];last=v[:2]
            if (v[6]>15 or t.force(i) or np.linalg.norm(est)>50) and i<150:
                print(name,i,round(b.d.qpos[0]-1.583-t.entry,2),np.round(est,1),np.round(v[6:],2))
            assert np.allclose(a['qpos'][i],b.d.qpos,atol=1e-8)
