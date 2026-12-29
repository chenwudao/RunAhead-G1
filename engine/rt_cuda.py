"""GPU-parallel emergency MPC with asymmetric joint targets, warm shift and device-side elite reduction."""
from batched import *
from recovery import expand

class Emergency(Batch):
    def __init__(self,b,n=256,H=20):
        self.seq=torch.zeros((n,H,27),device='cuda')
        self.seq[:,:,0]=3.7
        self.impulse=torch.zeros((H,3),device='cuda')
        super().__init__(b,n,H)
    def compute(self):
        s=self.s0;prev=self.prev;trace=[]
        self.xi[:,0]=self.mu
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
        return torch.stack((score,low,up,edge),1),score.topk(32).indices

    def search(self,b,t,rng,prior,backup,force,wet):
        # Candidate sequences are feedback commands, recomputed against each simulated state.
        std=np.array([.45,.39,.4,.21,.18,.17,.15,.16,.12,.14,.14,.14,.3,.26])
        if wet:std*=.45
        a=rng.normal(size=(self.N,4,14))*std
        a[:,:,0]+=3.63
        if not wet:
            sign=np.sign(force or b.d.qvel[1] or 1)
            a[:,:2,1:3]-=.45*sign
            a[:,:2,3]+=.17
            a[:,:2,4]+=.13*sign
        bounds=np.array([3.7,.75,.75,.48,.58,.5,.42,.46,.32,.50,.35,.35,.85,.70])
        a=np.clip(a,-bounds,bounds);a[:,:,0]=a[:,:,0].clip(1.9,3.7)
        seq=np.zeros((self.N,len(prior),27))
        seq[:,:,0]=3.7
        seq[:,:20]=np.repeat(expand(a),5,axis=1)
        for i,source in enumerate((prior,backup)):
            sl=slice(i*80,(i+1)*80)
            seq[sl]=(seq[sl]-np.r_[3.7,np.zeros(26)])*.33+source
            seq[sl,20:]=source[20:]
        seq[0]=prior;seq[1]=backup
        seq[2]=0;seq[2,:,0]=3.7
        seq[3]=seq[2];seq[3,:10,0]=2.8
        seq[:,:,0]=np.clip(seq[:,:,0],1.9,3.7)
        seq[:,:,1:3]=np.clip(seq[:,:,1:3],-.75,.75)
        self.seq.copy_(torch.from_numpy(np.ascontiguousarray(seq[:,:self.H],dtype='f')))
        state=self.wm.state(b);state[2]-=t.height(state[0])
        self.s0.copy_(torch.from_numpy(state));self.prev.copy_(torch.from_numpy(b.prev))
        self.phase.fill_((b.phase+b.d.time/b.p.get_total_time())%1)
        self.mu.fill_(t.friction(b.d.qpos[0]));self.nav.fill_(t.nav(b,3.7))
        self.impulse.zero_()
        if force:self.impulse[0,1]=force*.02/b.m.body_mass.sum()
        self.start.record()
        self.graph.replay()
        self.stop.record()
        metrics,idx=self.result
        order=idx.cpu().numpy().tolist()
        stats=metrics.cpu().numpy()
        self.ms=self.start.elapsed_time(self.stop)
        ids=list(range(4))
        # Ensure the ranking considers both free proposals and perturbations of feasible tails.
        for lo,hi in [(160,self.N),(4,80),(80,160)]:
            ids.append(lo+int(stats[lo:hi,0].argmax()))
        for j in order:
            if len(ids)>=12:break
            if j not in ids:ids.append(j)
        return seq[ids],stats[ids],ids
