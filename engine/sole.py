import ctypes as C
from runner import ROOT,np,mj
pace=C.CDLL(str(ROOT/'sole_clock.so')).paced
pace.argtypes=[C.c_void_p,C.c_void_p,C.c_int64,C.c_void_p,C.c_void_p]
pace.restype=None
def sense(b,deadline=0,ticks=None):
    v=np.empty(12)
    pace(b.m._address,b.d._address,deadline,None if ticks is None else ticks.ctypes.data,v.ctypes.data)
    return v

def initial(b):
    mj.mj_subtreeVel(b.m,b.d)
    return b.d.subtree_linvel[1,:2].copy()
