"""Candidate = speed, turn correction, side velocity, hip pitch, hip roll, flexion."""
import ctypes as C
from runner import mj,torch,np,ROOT
from track import START,clip
verify=C.CDLL(str(ROOT/'roll.so')).verify
verify.argtypes=[C.c_void_p]*3+[C.c_int]*3+[C.c_void_p]*9
verify.restype=None

def offsets(b):
    # Absolute offsets in radians applied on top of frozen PD targets.
    mat=np.zeros((21,3))
    for i,name in enumerate(b.names):
        if 'hip_pitch' in name: mat[i]=[1,0,-.48]
        if 'ankle_pitch' in name:mat[i]=[.25,0,-.52]
        if 'knee' in name:mat[i,2]=1
        if 'hip_roll' in name:mat[i,1]=1
        if 'ankle_roll' in name:mat[i,1]=-.55
        if 'shoulder_roll' in name:mat[i,1]=-1.25
        if 'shoulder_pitch' in name:mat[i,0]=-.65
    return mat

def apply(b,t,a,force):
    v,turn,side=a[:3]
    yaw=clip(t.nav(b,v)+turn,.75)
    obs=b.obs(v,yaw)
    obs[0,7]=float(2*side)
    b.prev=b.p.policy(obs)[0].numpy()
    b.d.xfrc_applied[b.m.body('torso_link').id,1]=force
    b.d.ctrl[:]=(b.p.default_joint_angles+b.p.action_scale*b.prev)[b.order]+offsets(b)@a[3:]
    mj.mj_step(b.m,b.d,nstep=b.steps)
    return yaw

class Contact:
    def __init__(self,b,t,threads=10):
        assert b.steps==20 and b.m.nu==21 and b.m.nq==28
        self.b=b
        self.pool=[mj.MjData(b.m) for _ in range(threads)]
        self.ptr=np.array([p._address for p in self.pool],np.uintp)
        self.ctx=np.array([START,t.entry,t.radius,t.pitch,b.phase,b.p.get_total_time(),0.],float)
        self.ids=np.array(b.order,np.int32)
        self.base=np.array(b.p.default_joint_angles[b.order],float)
        self.scale=np.array(b.p.action_scale[b.order],float)
        self.mat=offsets(b)
        weights=list(b.p.policy.state_dict().values())
        assert [tuple(p.shape) for p in weights]==[(512,74),(512,),(256,512),(256,),(128,256),(128,),(21,128),(21,)]
        self.net=torch.cat([p.flatten() for p in weights]).float().numpy()
    def run(self,plans,H):
        plans=np.ascontiguousarray(plans,dtype='d')
        assert plans.shape==(len(plans),12)
        out=np.empty((len(plans),10))
        prev=np.ascontiguousarray(self.b.prev,dtype='f')
        verify(self.b.m._address,self.b.d._address,self.ptr.ctypes.data,len(self.pool),len(plans),H,
               *[v.ctypes.data for v in (self.ctx,plans,self.ids,self.base,self.scale,self.mat,self.net,prev,out)])
        if not np.isfinite(out).all():raise ArithmeticError('nonfinite forecast')
        return out
