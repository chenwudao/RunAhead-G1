"""Contact rollout adapter. World target coordinates in metres, joint angles in radians."""
import ctypes as C
import numpy as np
from contact import Contact,ROOT,verify,offsets,clip,mj

native=C.CDLL(str(ROOT/'stepsim.so')).stepsim
native.argtypes=verify.argtypes
native.restype=None
class StepSim(Contact):
    def __init__(self,b,t):
        super().__init__(b,t,16)
        assert b.m.body('left_ankle_roll_link').id==7 and b.m.body('right_ankle_roll_link').id==13
    def evaluate(self,plans,persist=0):
        plans=np.ascontiguousarray(plans,dtype='d')
        assert plans.ndim==3 and plans.shape[2]==27
        self.ctx[-1]=persist
        out=np.empty((len(plans),40))
        prev=np.ascontiguousarray(self.b.prev,dtype='f')
        native(self.b.m._address,self.b.d._address,self.ptr.ctypes.data,len(self.pool),len(plans),plans.shape[1],
               *[v.ctypes.data for v in (self.ctx,plans,self.ids,self.base,self.scale,self.mat,self.net,prev,out)])
        if not np.isfinite(out).all():raise ArithmeticError('nonfinite forecast')
        return out

def contacts(b):
    bits=0
    for c in b.d.contact:
        if c.efc_address<0:continue
        i,j=b.m.geom_bodyid[c.geom]
        if not i or not j:
            if i+j==7:bits|=1
            if i+j==13:bits|=2
    return bits

def execute(b,t,a,force,events):
    yaw=clip(t.nav(b,a[0])+a[1],.75)
    obs=b.obs(a[0],yaw);obs[0,7]=float(2*a[2])
    b.prev=b.p.policy(obs)[0].numpy()
    b.d.xfrc_applied[b.m.body('torso_link').id,1]=force
    b.d.ctrl[:]=(b.p.default_joint_angles+b.p.action_scale*b.prev)[b.order]+offsets(b)@a[3:6]+a[6:]
    mask=contacts(b)
    for _ in range(20):
        mj.mj_step(b.m,b.d)
        nxt=contacts(b)
        if nxt!=mask:
            for leg in range(2):
                if nxt&(1<<leg) and not mask&(1<<leg):
                    events.append([b.d.time,leg+1,*b.d.xpos[7+6*leg,:2],*b.d.qpos[:2],b.d.qvel[1]])
            mask=nxt
    return yaw
