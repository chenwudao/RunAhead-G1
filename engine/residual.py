"""The only network inputs are present and past sensor observations and the gait clock."""
import torch,numpy as np
from torch import nn
from contact import offsets
from guard_bank import Bank
from runner import G1,ROOT
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(54,128),nn.ELU(),nn.Linear(128,96),nn.ELU())
        self.pi=nn.Linear(96,12);self.v=nn.Linear(96,1)
        nn.init.zeros_(self.pi.weight);nn.init.zeros_(self.pi.bias)
        self.dynamics=nn.Sequential(nn.Linear(46+12,96),nn.ELU(),nn.Linear(96,8))
    def forward(self,x):
        z=self.net(x)
        return self.pi(z),self.v(z).flatten()
class Control:
    def __init__(self,b,device):
        self.b=b;self.device=device
        self.policy=b.p.policy.to(device).eval()
        self.ids=torch.tensor(np.argsort(b.order),device=device)
        self.order=torch.tensor(b.order,device=device)
        self.base=self.t(b.p.default_joint_angles);self.scale=self.t(b.p.action_scale)
        self.mat=self.t(offsets(b).T)
        self.period=b.p.get_total_time()
        self.bank=Bank()
    def t(self,x):return torch.as_tensor(x,dtype=torch.float32,device=self.device)
    def launch(self,phase):
        self.b.phase=phase
        return self.bank.lookup(self.b,'launch',blend=False)[0]
    def observe(self,s,last,mem,phase):
        q=s[:,:28];v=s[:,28:55];sensor=s[:,55:67]
        w,x,y,z=q[:,3:7].unbind(1)
        roll=2*(w*x+y*z);pitch=2*(w*y-z*x)
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        rate=phase*6.2831853
        # Use nominal unloaded mass only; no payload/ground parameters.
        f=((sensor[:,1]-last)*1939.5-sensor[:,4])/550.
        f=f.clamp(-1.4,1.4)
        mem=.92*mem+.28*f
        core=torch.stack([q[:,1],(q[:,2]-.72)*4,roll*2,pitch*2,yaw,v[:,0]-3.6,v[:,1],v[:,2],
             v[:,3]*.25,v[:,4]*.25,v[:,5]*.25,sensor[:,1],sensor[:,4]/500,sensor[:,5]/800,
             f,mem,sensor[:,7],sensor[:,9],rate.sin(),rate.cos(),
             (s[:,68]-q[:,1])*3,(s[:,71]-q[:,1])*3,s[:,69]*4,s[:,72]*4],1)
        obs=torch.cat((core,q[:,7:19],v[:,6:16]*.05),1).clamp(-4,4)
        return obs,mem,yaw
    def execute(self,s,obs,yaw,prev,seq,res):
        q=s[:,:28];v=s[:,28:55]
        a=res.tanh()
        strength=(.23+obs[:,15].abs()+obs[:,11].abs()*.65+obs[:,0].abs()*.9+obs[:,17]*2).clamp(max=1.)
        a=a*strength[:,None]
        turn=((-2.1*yaw-.65*q[:,1]).clamp(-.75,.75)+seq[:,1]+.55*a[:,0]).clamp(-.75,.75)
        side=(seq[:,2]+.7*a[:,1]).clamp(-.75,.75)
        speed=(seq[:,0]+.5*a[:,2]).clamp(2.,3.95)
        w,x,y,z=q[:,3:7].unbind(1)
        gravity=torch.stack((2*(w*y-z*x),-2*(w*x+y*z),1-2*(w*w+z*z)),1)
        baseobs=torch.cat((v[:,3:6],gravity,torch.stack((speed,side,turn),1)*2,
             q[:,7:].index_select(1,self.ids)-self.base,v[:,6:].index_select(1,self.ids)*.05,
             prev,obs[:,18:20]),1)
        act=self.policy(baseobs)
        u=(self.base+act*self.scale).index_select(1,self.order)+seq[:,3:6]@self.mat+seq[:,6:]
        for l in range(2):
            j=l*6
            u[:,j]+=.17*a[:,3+3*l]
            u[:,j+1]+=.25*a[:,4+3*l]
            u[:,j+3]+=.20*a[:,5+3*l]
            u[:,j+4]-=.10*a[:,5+3*l]
            u[:,j+5]+=.13*a[:,9+l]-.09*a[:,4+3*l]
            u[:,14+4*l]+=.4*a[:,11]
        return u,act,speed,turn,side
def augment(net,x,ver):
    empty=x.new_zeros((len(x),12))
    return torch.cat((x,net.dynamics(torch.cat((x,empty),1)).clamp(-2,2) if ver>=14 else empty[:,:8]),1)
