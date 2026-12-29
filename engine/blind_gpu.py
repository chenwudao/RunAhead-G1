"""GPU-parallel emergency MPC with asymmetric joint targets, warm shift and device-side elite reduction."""
from batched import *
from recovery import expand

class Futures(Batch):
    def __init__(self,b,n=288,H=16):
        self.seq=torch.zeros((n,H,27),device='cuda')
        self.seq[:,:,0]=3.7
        self.impulse=torch.zeros((H,n,3),device='cuda')
        self.friction=f(np.ones(n))
        super().__init__(b,n,H)
    def compute(self):
        s=self.s0;prev=self.prev;trace=[]
        self.xi[:,0]=self.friction
        xi=(self.xi-self.x0)/self.xs
        for i in range(self.H):
            a=self.seq[:,i]
            phase=(self.phase+self.dtphase*i)*(2*torch.pi)
            w,x,y,z=s[:,3:7].unbind(1)
            gravity=torch.stack((2*(w*y-z*x),-2*(z*y+w*x),1-2*(w*w+z*z)),1)
            commands=torch.stack((a[:,0],a[:,2],torch.clamp(self.nav+a[:,1],-.75,.75)),1)
            obs=torch.cat((s[:,39:42],gravity,commands*2,
                           s[:,7:36].index_select(1,self.ids)-self.base,
                           s[:,42:].index_select(1,self.ids)*.05,prev,
                           phase.sin().expand(self.N,1),phase.cos().expand(self.N,1)),1)
            prev=self.policy(obs)
            ctrl=(self.base+prev*self.scale).index_select(1,self.order)+a[:,3:6]@self.mat+a[:,6:]
            s=self.step(s,ctrl,xi)
            s[:,36:39]+=self.impulse[i]
            trace.append(torch.stack((s[:,2],1-2*(s[:,4]**2+s[:,5]**2),s[:,0],s[:,1],s[:,37],s[:,38]),1))
        y=torch.stack(trace,dim=1)
        low=y[:,:,0].amin(1);up=y[:,:,1].amin(1)
        edge=y[:,:,3].abs().amax(1)
        score=y[:,-1,2]-self.s0[:,0]-.75*edge-.24*y[:,-1,4].abs()
        score-=6*(.60-low).relu()+5*(.83-up).relu()+8*(edge-.81).relu()
        score-=.04*self.seq[:,:,6:].square().sum(2).mean(1)
        score=score.nan_to_num(-1e4)
        sc=score.reshape(-1,3)
        robust=.45*sc.mean(1)+.55*sc.amin(1)
        return torch.stack((score,low,up,edge),1),robust.topk(12).indices

    def search(self,states,prev,phi,seq,scenarios,lead,nav):
        self.seq.copy_(torch.from_numpy(np.repeat(seq[:,:self.H],3,0).astype('f')))
        self.s0.copy_(f(np.tile(states,(len(seq),1))))
        self.prev.copy_(f(np.tile(prev,(len(seq),1))))
        self.phase.fill_(phi%1)
        self.nav.fill_(nav)
        self.friction.copy_(f(np.tile([w[0] for w in scenarios],len(seq))))
        impulses=np.zeros((self.H,3,3),'f')
        for w,(_,fy,k) in enumerate(scenarios):
            impulses[:max(0,k-lead),w,1]=fy*.02/38.79
        self.impulse.copy_(f(np.tile(impulses,(1,len(seq),1))))
        self.start.record();self.graph.replay();self.stop.record()
        metrics,idx=self.result
        ranking=idx.cpu().numpy().tolist()
        stats=metrics.cpu().numpy().reshape(-1,3,4)
        self.ms=self.start.elapsed_time(self.stop)
        return ranking,stats
