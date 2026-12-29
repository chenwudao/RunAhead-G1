"""V5 plan as reference; asynchronous GPU search and bounded residual PPO."""
from guard_worker import *
from race7_worker import serve
from race10 import Search
from race8 import FootEvidence
from guarded import Pilot as Guard
from residual import Actor,Control,augment,G1,torch
class Planner(Blind):
    slip=Search.slip
    def decide(self,r):
        if r['first'] and r['kind']=='wet':return self.slip(r)
        tic=clock()
        b,t=self.b,self.t
        load_state(b,r)
        b.m.geom('floor').friction[0]=r['mu']
        if self.reg:
            r['state']=snapshot(b)
            return self.reg.decide(r)
        wet=r['kind']=='wet'
        lead=r['lead'];cmd=r['buffer'];multi=True
        scenarios=worlds(r['mu'],r['impulse'],multi)
        models=[];states=[];prev=[]
        for mu,fy,k in scenarios:
            b.m.geom('floor').friction[0]=mu
            c=b.clone()
            for i in range(lead):forward(c,t,cmd[i],fy if i<k else 0.)
            states.append(self.gpus[0].wm.state(c));prev.append(c.prev);models.append(c)
        mid=models[1]
        prior,match=self.bank.lookup(mid,r['kind'],0,r['travel']+mid.d.qpos[0]-b.d.qpos[0],
                                    r['mu'],self.variant!='nearest')
        backup=shift(cmd,lead)
        if match['dist']>3:prior=backup.copy()
        gpu=self.gpus[int(r['first'])]
        std=np.array([.50,.39,.4,.21,.18,.17,.15,.16,.12,.14,.14,.14,.3,.26])*(.48 if wet else 1.)
        a=self.rng.normal(size=(96,4,14))*std
        a[:,:,0]+=3.6
        if not wet:
            sign=np.sign(r['impulse'] or mid.d.qvel[1] or 1.)
            a[:,:2,1:3]-=.42*sign
            a[:,:2,3]+=.2
            a[:,:2,4]+=.15*sign
        seq=np.tile(blank(),(96,1,1));seq[:,:20]=np.repeat(expand(a),5,axis=1)
        for sl,base in [(slice(0,32),prior),(slice(32,64),backup)]:
            seq[sl]=(seq[sl]-blank())*.37+base
        seq[0]=prior;seq[1]=backup;seq[2]=.5*(prior+backup)
        if not wet:
            # Keep a symmetric recovery pose among the candidates for the worst branch.
            direction=np.sign(r['impulse'] or mid.d.qvel[1] or mid.d.qpos[1])
            seq[2]=blank()
            seq[2,:9,1:6]=[-.62*direction,-.62*direction,.30,.22*direction,.02]
            seq[2,9:18,1:6]=[-.5*direction,-.4*direction,.15,.07*direction,.04]
        seq[3]=traction(blank(),r['mu'],.27,-.045) if wet and self.variant!='nearest' else blank()
        seq[:,:,0]=np.clip(seq[:,:,0],1.9,3.7);seq[:,:,1:3]=np.clip(seq[:,:,1:3],-.75,.75)
        rank,stats=gpu.search(states,prev,mid.phase+mid.d.time/mid.p.get_total_time(),seq,
                               scenarios,lead,t.nav(mid,3.7))
        ids=[0,1,2]
        for x in rank:
            if x not in ids:ids.append(x)
            if len(ids)==4:break
        horizon=10 if r['first'] else 28
        block=np.concatenate([np.tile(cmd[:lead],(4,1,1)),seq[ids,:horizon-lead]],axis=1)
        out=self.ph.check(b,scenarios,block,lead)
        score,feet=cost(out.reshape(-1,40),horizon,wet)
        score=score.reshape(4,3)+.07*stats[ids,:,0]
        # Don't replace a stable tail for a marginal projected gain.
        score[1]+=.04
        # Predicted terminal height, lateral escape speed, and a viability margin.
        score-=3.2*np.maximum(.615-out[:,:,9],0)+1.6*np.maximum(.84-out[:,:,3],0)
        score-=.72*np.maximum(abs(out[:,:,1]+.25*out[:,:,7])-.68,0)
        score-=.35*np.maximum(2.5-out[:,:,10],0)
        score[0]+=.035
        if wet and self.variant!='nearest':score[0]+=.045
        robust=.45*score.mean(1)+.55*score.min(1)
        j=int(robust.argmax());pick=ids[j]
        z=dict(frame=r['frame'],target=r['frame']+lead,epoch=r['epoch'],kind=r['kind'],start=tic,
            observed=r['observed'],request=r['request'],cuda_ms=gpu.ms,candidates=gpu.N,
            checked=12,mu=r['mu'],force=r['impulse'],pick=pick,match=match,ids=ids,worlds=scenarios,
            neural=stats[ids].tolist(),scores=score.tolist(),robust=robust.tolist(),contact=out[:,:,:12].tolist(),
            selected=('library','tail','blend' if wet else 'brace','nominal')[pick] if pick<4 else 'gpu',
            landing=feet[j*3+1].tolist(),ready=clock())
        return 'plan',z,seq[pick],mid.d.qpos.copy()


def worker(sock,urgent):serve(sock,urgent,Planner)

class Hybrid(Guard):
    def __init__(self,mode,bank):
        self.ver=int(mode[1:])
        self.c=Control(G1(),'cpu')
        self.net=Actor()
        self.net.load_state_dict(torch.load(ROOT/f'ppo{self.ver}.pt',weights_only=True,map_location='cpu'))
        self.net.eval()
        self.plans=[];self.events=[]
        for _ in range(6):self.net(torch.zeros(1,54))
    def begin(self,phase,sockets,bank,v0):
        super().__init__(phase,sockets,bank,'guard',v0)
        self.obs=FootEvidence(v0,self.obs.mass)
        self.mem=torch.zeros(1);self.last=self.c.t([v0[1]]);self.phase=phase
    def act(self,i,q,v,z,feet,obs):
        prev=self.c.t(self.b.prev)[None]
        base,cmd,yaw,interrupt=super().control(i,q,v,z,obs)
        c=self.c
        S=c.t(np.concatenate([q,v,z,feet,np.zeros(3)]))[None]
        x,self.mem,yaw=c.observe(S,self.last,self.mem,c.t([self.phase+.02*i/c.period]))
        self.last=S[:,56].clone()
        context=augment(self.net,x,self.ver)
        act,_=self.net(context)
        u,new,*_=c.execute(S,x,yaw,prev,c.t(cmd[None]),act)
        # Limit changes to the bank's verified first support; apply more during following steps.
        risk=min(1.,abs(z[1])*.65+abs(q[1])+.4*abs(float(self.mem[0])))
        gain=(.12+.25*risk) if 4<=i-self.shock<45 else (.10 if self.obs.wet else .055+.10*risk)
        delta=np.clip((u[0].numpy()-base)*gain,-.085,.085)
        self.b.prev=((1-gain)*self.b.prev+gain*new[0].numpy()).astype('f')
        return base+delta,np.r_[act[0].numpy(),gain,delta,context[0,46:].numpy()],interrupt
