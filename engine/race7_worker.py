"""Blind planners run in spawned processes, without the plant's model or schedule."""
import copy
from stride import momentum,step_reference
from rt_planner import *
from guard_bank import Bank,worlds,expand,traction
from blind_gpu import Futures
from step_physics import native
from runner import ROOT
from joint import NOM
import ctypes as C

verify=C.CDLL(str(ROOT/'guard_ensemble.so')).ensemble
verify.argtypes=native.argtypes
verify.restype=None
class Verify(StepSim):
    def __init__(self,b,t):
        super().__init__(b,t)
        self.models=[copy.copy(b.m) for _ in range(3)]
        for m in self.models:m.opt.timestep=.002
        self.ptrs=np.array([m._address for m in self.models],dtype=np.uintp)
    def check(self,starts,scenarios,plans,lead):
        # Each world is advanced through the same committed prefix before its own proposal.
        x=np.ascontiguousarray(np.repeat(plans,3,axis=0),dtype='d')
        assert x.shape[2]==27 and x.shape[0]<=16
        ctx=np.tile(self.ctx,(3,1));data=starts.d
        out=np.zeros((len(x),40))
        for i,(mu,fy,k) in enumerate(scenarios):
            self.models[i].geom('floor').friction[0]=mu
            self.models[i].geom('floor').priority[0]=2
            ctx[i,-1]=k
            out[i::3,0]=fy
        prev=np.ascontiguousarray(starts.prev,dtype='f')
        verify(self.ptrs.ctypes.data,data._address,self.ptr.ctypes.data,len(self.pool),len(x),x.shape[1],
          *[v.ctypes.data for v in (ctx,x,self.ids,self.base,self.scale,self.mat,self.net,prev,out)])
        return out.reshape(-1,3,40)

def load_state(b,r):
    mj.mj_resetData(b.m,b.d)
    b.d.time=r['time'];b.d.qpos[:]=r['q'];b.d.qvel[:]=r['v']
    b.prev=r['prev'].copy()
    mj.mj_forward(b.m,b.d)

def forward(b,t,cmd,fy):
    a=cmd
    yaw=np.clip(t.nav(b,a[0])+a[1],-.75,.75)
    obs=b.obs(a[0],yaw);obs[0,7]=float(2*a[2])
    b.prev=b.p.policy(obs)[0].numpy()
    b.d.xfrc_applied[16,1]=fy
    b.d.ctrl[:]=(b.p.default_joint_angles+b.p.action_scale*b.prev)[b.order]+offsets(b)@a[3:6]+a[6:]
    mj.mj_step(b.m,b.d,nstep=b.steps)

class Blind:
    def __init__(self,regular,gpus,phase,bank,launch,variant):
        t=self.t=Track('push',0.,0)
        t.phase=phase;t.entry=0;t.hit=-999
        b=self.b=t.build()
        b.m.geom('floor').priority[0]=2
        self.reg=Forecaster(b,t,regular,None,None,launch,False) if regular is not None else None
        self.ph=Verify(b,t) if gpus else None
        self.gpus=gpus;self.bank=bank;self.variant=variant
        self.rng=np.random.default_rng(721)
        b.p.policy(b.obs(3.7))
        if self.ph:
            self.ph.check(b,worlds(.9,0,True),np.zeros((4,2,27)),0)
    def decide(self,r):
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
        # Predict an optional V6 capture step without executing it.
        crossref=None
        if not wet:
            mj.mj_forward(mid.m,mid.d)
            seq[3],crossref=step_reference(.65*prior+.35*backup,mid,momentum(mid),r['impulse'],.68)
        self.extras(seq,mid,r,wet)
        rank,stats=gpu.search(states,prev,mid.phase+mid.d.time/mid.p.get_total_time(),seq,
                               scenarios,lead,t.nav(mid,3.7))
        high=not wet and (abs(r['impulse'])>330 or abs(mid.d.qvel[1])>.9 or abs(mid.d.qpos[1])>.55)
        ids=self.select(rank,stats,high,wet,r)
        horizon=self.depth(r,wet)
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
        fallback=int(np.argmax(robust[:3]))
        reference=robust[fallback]
        j,trace=self.choose(robust,score,out,ids,r,wet,high)
        pick=ids[j]
        z=dict(frame=r['frame'],target=r['frame']+lead,epoch=r['epoch'],kind=r['kind'],start=tic,
            observed=r['observed'],request=r['request'],cuda_ms=gpu.ms,candidates=gpu.N,
            checked=12,mu=r['mu'],force=r['impulse'],pick=pick,match=match,ids=ids,reference=ids[fallback],gain=float(robust[j]-reference),intervention=trace,step_target=crossref,worlds=scenarios,
            neural=stats[ids].tolist(),scores=score.tolist(),robust=robust.tolist(),contact=out[:,:,:12].tolist(),
            selected=self.action_name(pick,wet),
            landing=feet[j*3+1].tolist(),ready=clock())
        return 'plan',z,seq[pick],mid.d.qpos.copy()

    def extras(self,seq,mid,r,wet):
        pass

    def depth(self,r,wet):
        return 11 if r['first'] else 25

    def select(self,rank,stats,high,wet,r):
        best=next(i for i in rank if i>2)
        return [0,1,2,3 if high else best]

    def action_name(self,x,wet):
        return ('library','tail','blend' if wet else 'brace','nominal' if wet else 'cross')[x] if x<4 else 'gpu'

    def choose(self,robust,scores,out,ids,r,wet,high):
        incumbent=int(robust[:3].argmax())
        challenger=int(robust.argmax())
        if challenger!=3:return incumbent,'retain'
        margin=.035 if wet else .09
        if robust[3]-robust[incumbent]<margin or scores[3].min()<scores[incumbent].min()-.02:
            return incumbent,'veto'
        return challenger,'switch'

@inference_mode()
def serve(sock,urgent,policy):
    set_num_threads(1)
    os.sched_setaffinity(0,set(range(2,16) if urgent else range(16,32)) & os.sched_getaffinity(0))
    bank=Bank(); b=Track('push',0.,0).build()
    regular=None;gpus=[]
    if urgent:
        gpus=[Futures(b,H=14),Futures(b,H=8)]
        for g in gpus:g.graph.replay()
    else:
        regular=Batch(b);regular.predict(b,Track('push',0.,0),np.tile(NOM,(128,2)))
    while True:
        sock.setblocking(True)
        m=read(sock)
        if m[0]=='quit':return
        if m[0]=='init':
            obj=policy(regular,gpus,m[1],bank,m[2],m[3])
            send(sock,('ok',));continue
        if m[0]=='flush':send(sock,('ok',));continue
        req=m[1]
        assert set(req)==set('q v prev time frame observed request epoch buffer kind lead first mu impulse travel'.split())
        msg=obj.decide(req)
        sock.setblocking(False);send(sock,msg)





def worker(sock,urgent):serve(sock,urgent,Blind)
