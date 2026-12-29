"""CUDA graph for closed-loop SuperMimic predictions, one batch per planning tick.
State, policy, orientation math and dynamics remain on device across the horizon.
"""
import copy,time
import numpy as np
import torch
from contact import offsets
from forecast import Forecast

def quatmul(a,b):
    w,x,y,z=a.unbind(1);p,q,r,s=b.unbind(1)
    return torch.stack((w*p-x*q-y*r-z*s,w*q+x*p+y*s-z*r,
                        w*r-x*s+y*p+z*q,w*s+x*r-y*q+z*p),1)

def rotate(a,c,s):
    return torch.stack((c*a[:,0]-s*a[:,1],s*a[:,0]+c*a[:,1],a[:,2]),1)

def f(x):
    return torch.as_tensor(x,dtype=torch.float32,device='cuda')

class Batch:
    def __init__(self,b,n=128,H=20):
        self.N=n;self.H=H
        self.wm=w=Forecast(b)
        self.policy=copy.deepcopy(b.p.policy).eval().cuda()
        self.j=torch.tensor(w.j,device='cuda')
        self.ids=torch.tensor(np.array(w.j)[np.argsort(b.order)],device='cuda')
        self.order=torch.tensor(b.order,device='cuda')
        self.mat=f(offsets(b).T.copy())
        self.base=f(b.p.default_joint_angles);self.scale=f(b.p.action_scale)
        self.dtphase=.02/b.p.get_total_time()
        self.scales=f(w.in_scale),f(w.out_scale)
        self.wbase=f(w.default[w.j]);self.wscale=f(w.scale[w.j])
        self.x0=f(w.x0);self.xs=f(w.xs)
        self.s0=f(np.tile(w.state(b),(n,1)));self.prev=f(np.zeros((n,21)))
        self.phase=f([b.phase]);self.mu=f([1.])
        self.actions=f(np.tile([3.7,0,0,0,0,0],(n,2)))
        self.nav=f(np.zeros(n))
        self.mask=f(np.isin(np.arange(29),w.j).astype(float))
        self.dummy=torch.zeros((n,29),device='cuda')
        self.xi=torch.zeros((n,33),device='cuda')
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.compute()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.result=self.compute()
        self.graph.replay()
        torch.cuda.synchronize()
        self.start=torch.cuda.Event(enable_timing=True)
        self.stop=torch.cuda.Event(enable_timing=True)

    def step(self,s,ctrl,xi):
        q=s[:,3:7]
        w,x,y,z=q.unbind(1)
        angle=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        c,h=torch.cos(angle),torch.sin(angle)
        a,u=torch.cos(angle*.5),torch.sin(angle*.5)
        w,x,y,z=a*w+u*z,a*x+u*y,a*y-u*x,a*z-u*w
        rot=torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*y+z*w),
                         1-2*(x*x+z*z),2*(x*z-y*w),2*(y*z+x*w)),1)
        feat=torch.cat((s[:,2:3],rot,rotate(s[:,36:39],c,-h),s[:,39:42],s[:,7:36],s[:,42:]),1)
        act=self.dummy.scatter(1,self.j.expand(self.N,-1),(ctrl-self.wbase)/self.wscale)
        d=self.wm.model(feat/self.scales[0],act,xi)*self.scales[1]
        vel=s[:,36:39]+rotate(d[:,:3],c,h)
        omega=s[:,39:42]+d[:,3:6]
        qd=(s[:,42:]+d[:,6:35])*self.mask
        pos=s[:,:3]+vel*.02+rotate(d[:,35:38],c,h)
        rotvec=omega*.02+d[:,38:41]
        length=torch.linalg.vector_norm(rotvec,dim=1,keepdim=True).clamp_min(1e-9)
        dq=torch.cat((torch.cos(.5*length),rotvec*(torch.sin(.5*length)/length)),1)
        qr=torch.nn.functional.normalize(quatmul(q,dq),dim=1)
        qp=(s[:,7:36]+qd*.02+d[:,41:])*self.mask
        return torch.cat((pos,qr,qp,vel,omega,qd),1)

    def compute(self):
        s=self.s0;prev=self.prev;trace=[]
        self.xi[:,0]=self.mu
        xi=(self.xi-self.x0)/self.xs
        for i in range(self.H):
            a=self.actions[:,:6] if i<10 else self.actions[:,6:]
            phase=(self.phase+self.dtphase*i)*(2*torch.pi)
            w,x,y,z=s[:,3:7].unbind(1)
            gravity=torch.stack((2*(w*y-z*x),-2*(z*y+w*x),1-2*(w*w+z*z)),1)
            commands=torch.stack((a[:,0],a[:,2],torch.clamp(self.nav+a[:,1],-.75,.75)),1)
            obs=torch.cat((s[:,39:42],gravity,commands*2,
                           s[:,7:36].index_select(1,self.ids)-self.base,
                           s[:,42:].index_select(1,self.ids)*.05,prev,
                           phase.sin().expand(self.N,1),phase.cos().expand(self.N,1)),1)
            prev=self.policy(obs)
            ctrl=(self.base+prev*self.scale).index_select(1,self.order)+a[:,3:]@self.mat
            s=self.step(s,ctrl,xi)
            trace.append(torch.stack((s[:,2],1-2*(s[:,4]**2+s[:,5]**2),s[:,0],s[:,1],s[:,37],s[:,38]),1))
        return torch.stack(trace,dim=1)

    def predict(self,b,t,actions):
        self.actions.copy_(torch.from_numpy(actions))
        state=self.wm.state(b);state[2]-=t.height(state[0])
        self.s0.copy_(torch.from_numpy(state))
        self.prev.copy_(torch.from_numpy(b.prev))
        self.phase.fill_((b.phase+b.d.time/b.p.get_total_time())%1.)
        self.mu.fill_(t.friction(b.d.qpos[0]))
        self.nav.fill_(t.nav(b,3.7))
        self.start.record()
        self.graph.replay()
        self.stop.record()
        y=self.result.cpu().numpy()
        self.ms=self.start.elapsed_time(self.stop)
        if not np.isfinite(y).all():raise ArithmeticError('invalid GPU predictions')
        return y

if __name__=='__main__':
    from trial import cases,predict
    torch.set_num_threads(1)
    with torch.inference_mode():
        current=next(cases());b=current.build()
        sim=Batch(b)
        plans=np.tile([3.7,0,0,0,0,0],(sim.N,2))
        plans[:,0]=plans[:,6]=np.linspace(1.9,3.7,sim.N)
        for k in range(4):
            st=time.perf_counter();out=sim.predict(b,current,plans);print(sim.ms,(time.perf_counter()-st)*1000)
        ref=predict(b,current,sim.wm,plans[:,0])
        print('max abs delta',abs(ref-out.transpose(1,0,2)[:,:,:4]).max(axis=(1,2)))
