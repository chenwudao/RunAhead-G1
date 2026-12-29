"""Headless G1 running; no hardware transport."""
import copy
import sys
from pathlib import Path
import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SIM = ROOT / 'robot_rl-main/transfer/sim'
sys.path.insert(0, str(SIM))
from rl_policy import RLPolicy

class G1:
    def __init__(self, model=None):
        self.p = RLPolicy(str(ROOT/'policy_parameters.yaml'), str(ROOT/'policy.pt'))
        self.p.policy = torch.jit.load(str(ROOT/'policy.pt'), map_location='cpu').eval()
        self.m = m = model if model is not None else mj.MjModel.from_xml_path(str(SIM/'robots/g1/g1_21j_basic_scene.xml'))
        self.names = [m.joint(i+1).name for i in range(m.nu)]
        assert m.nu == 21 and list(m.actuator_trnid[:,0]) == list(range(1,22))
        self.order = [self.p.get_joint_names().index(n) for n in self.names]
        m.actuator_gainprm[:,0] = np.asarray(self.p.get_kp())[self.order]
        m.actuator_biasprm[:,1] = -m.actuator_gainprm[:,0]
        m.actuator_biasprm[:,2] = -np.asarray(self.p.get_kd())[self.order]
        self.steps = round(self.p.get_dt()/m.opt.timestep)
        assert abs(self.steps*m.opt.timestep-0.02)<1e-7
        self.reset()

    def reset(self, phase=.625):
        self.d = d = mj.MjData(self.m)
        for dst,src,n in [(d.qpos,self.p.get_valid_ic_pos(),7),(d.qvel,self.p.get_valid_ic_vel(),6)]:
            dst[:n] = src[:n]
            dst[n:] = np.asarray(src[n:])[self.order]
        mj.mj_forward(self.m,d)
        self.phase = phase
        self.prev = np.zeros(21,dtype=np.float32)

    def clone(self):
        b = copy.copy(self)
        b.d = copy.copy(self.d)
        b.prev = self.prev.copy()
        return b

    def obs(self, v, yaw=0.):
        d,p = self.d,self.p
        p.action_isaac = self.prev
        p.last_zero_time = -self.phase*p.get_total_time()
        return p.create_obs(d.qpos[:7],d.qvel[3:6],d.qpos[7:],d.qvel[6:],
                            d.time,np.array([v,0.,yaw]),self.names)

    def step(self, action):
        self.prev = action.copy()
        self.d.ctrl[:] = (self.p.default_joint_angles + self.p.action_scale*action)[self.order]
        mj.mj_step(self.m,self.d,nstep=self.steps)

    def upright(self):
        return 1-2*np.dot(self.d.qpos[4:6],self.d.qpos[4:6])

    def fallen(self):
        return self.d.qpos[2]<.42 or self.upright()<.48 or not np.isfinite(self.d.qpos).all()

@torch.inference_mode()
def test():
    torch.set_num_threads(1)
    b=G1()
    for phase in [.5,0.,.375,.625]:
        for v in [2.,2.8,3.2,3.6]:
            b.reset(phase)
            start=b.d.qpos[0]
            for i in range(500):
                b.step(b.p.policy(b.obs(v))[0].numpy())
                if b.fallen():break
            print(phase,v,round(b.d.time,2),round((b.d.qpos[0]-start)/b.d.time,3),b.fallen(),flush=True)

if __name__=='__main__': test()
