"""Frozen SuperMimic dynamics adapter, 21 actuated joints -> 29 slots.
Unsupported wrist and waist axes are held at zero. Short horizon only.
"""
import json,sys
from pathlib import PosixPath
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from runner import ROOT
sys.path.insert(0,str(ROOT/'SuperMimic-Repro-Sim2Real-main/src'))
from supermimic.world_model.dynamics import DynamicsMLP

class Forecast:
    def __init__(self,b):
        meta=json.loads((ROOT/'sm.json').read_text())
        self.j=[meta['joint_names'].index(n) for n in b.names]
        self.default=np.array(meta['default_joint_pos'])
        self.scale=np.array(meta['action_scale'])
        assert len(set(self.j))==21 and meta['control_dt']==.02
        with torch.serialization.safe_globals([PosixPath]):
            ck=torch.load(ROOT/'e13i_0291000/ckpt_e13i_0291000.pt',map_location='cpu',weights_only=True)
        weights={k.removeprefix('dynamics.'):v for k,v in ck['wm'].items() if k.startswith('dynamics.')}
        hidden=tuple(v.shape[0] for k,v in weights.items() if k.endswith('weight'))[:-1]
        self.model=DynamicsMLP(hidden=hidden)
        self.model.load_state_dict(weights)
        self.model.eval().cuda()
        spec=ck['config']['world_model']['state_spec']
        def expand(key,sizes):
            return np.repeat(spec[key],sizes)
        self.in_scale=expand('in_scale',[1,6,3,3,29,29])
        self.out_scale=expand('out_scale',[3,3,29,3,3,29])
        self.x0=np.asarray(spec['xi_offset'])
        self.xs=np.asarray(spec['xi_scale'])
        assert spec['dt']==.02 and spec['explicit_integration']

    def state(self,b):
        s=np.zeros(71)
        s[:7]=b.d.qpos[:7]
        s[36:42]=b.d.qvel[:6]
        s[np.array(self.j)+7]=b.d.qpos[7:]
        s[np.array(self.j)+42]=b.d.qvel[6:]
        return s

    @torch.inference_mode()
    def predict(self,states,ctrl,mu=.75):
        s=np.atleast_2d(states)
        q=Rotation.from_quat(s[:,[4,5,6,3]])
        r=q.as_matrix()
        yaw=Rotation.from_euler('z',np.arctan2(r[:,1,0],r[:,0,0]))
        orient=(yaw.inv()*q).as_matrix()[:,:,:2].reshape(len(s),6)
        feat=np.c_[s[:,2],orient,yaw.inv().apply(s[:,36:39]),s[:,39:42],s[:,7:36],s[:,42:71]]
        u=np.zeros((len(s),29))
        u[:,self.j]=(np.asarray(ctrl)-self.default[self.j])/self.scale[self.j]
        xi=np.zeros((len(s),33))
        xi[:,0]=mu
        args=[torch.as_tensor(x,dtype=torch.float32,device='cuda') for x in (feat/self.in_scale,u,(xi-self.x0)/self.xs)]
        d=self.model(*args).cpu().numpy()*self.out_scale
        y=s.copy()
        y[:,36:39]+=yaw.apply(d[:,:3])
        y[:,39:]+=d[:,3:35]
        y[:,:3]+=.02*y[:,36:39]+yaw.apply(d[:,35:38])
        y[:,[4,5,6,3]]=(q*Rotation.from_rotvec(.02*y[:,39:42]+d[:,38:41])).as_quat()
        y[:,7:36]+=.02*y[:,42:]+d[:,41:]
        fixed=np.setdiff1d(np.arange(29),self.j)
        y[:,7+fixed]=0
        y[:,42+fixed]=0
        if not np.isfinite(y).all():raise ValueError('nonfinite forecast')
        return y
