"""PPO in vectorized MuJoCo. All training seeds are generated without any benchmark files."""
from expedition import *
from residual import *
import sys,ctypes as C,random,json,time,os
from pathlib import Path
sim=C.CDLL(str(ROOT/'fleet.so')).fleet
sim.argtypes=[C.c_int]+[C.c_void_p]*5;sim.restype=None
ver=int(sys.argv[1]);iters=int(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=False)
seed=348211+ver;g=random.Random(seed);torch.manual_seed(seed);np.random.seed(seed)
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True
device='cuda';N=80;H=48
b=G1();c=Control(b,device);net=Actor().to(device)
if ver>11:net.load_state_dict(torch.load(ROOT/f'ppo{ver-1}.pt',map_location=device,weights_only=True))
opt=torch.optim.Adam(net.parameters(),lr=.00045 if ver==11 else .00023)
print(dict(ver=ver,seed=seed,N=N,H=H,iters=iters,gpu=torch.cuda.get_device_name(),algo='PPO',epochs=4,clip=.2,dt=.02),flush=True)
env=[sample(g,ver,i,True) for i in range(N)]
models=[model(r,b) for r in env];ds=[init(m,b) for m in models]
pm=np.array([m._address for m in models],np.uintp);pd=np.array([d._address for d in ds],np.uintp)
s=np.zeros((N,76));step=np.zeros(N,int);schedule=np.zeros((N,330));floor=np.zeros((N,540))
commands=np.zeros((N,37,27));commands[:,-1,0]=3.7;phase=np.zeros(N)
prev=torch.zeros(N,21,device=device);mem=torch.zeros(N,device=device)
foot=np.zeros(N,int);touch=np.zeros(N,int);stamp=np.zeros(N,int)
log=(out/'episodes.jsonl').open('w')
def reset(i):
    r=env[i];d=ds[i];m=models[i]
    mj.mj_resetData(m,d);d.qpos[:28]=b.d.qpos;d.qvel[:27]=b.d.qvel
    mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
    s[i]=0;s[i,:28]=d.qpos[:28];s[i,28:55]=d.qvel[:27];s[i,55:58]=d.subtree_linvel[1]
    s[i,67:73]=d.xpos[[7,13]].ravel()
    step[i]=0;phase[i]=g.uniform(.595,.655);commands[i,:36]=c.launch(phase[i])
    schedule[i]=0;stamp[i]=999
    if r['pulses']:
        k=g.randint(40,112);stamp[i]=k
        width=g.randint(5,8) if r['name'] in ('persistent','mixed') else g.randint(3,7)
        schedule[i,k:k+width]=g.choice([-1,1])*g.uniform(240,600)
        if r['name']=='mixed':
            j=k+g.randint(16,34);schedule[i,j:j+4]=-np.sign(schedule[i,k])*g.uniform(90,300)
    foot[i]=touch[i]=0
for i in range(N):
    reset(i)
    floor[i]=[elevation(env[i],k*.05) for k in range(540)]
(out/'training_domains.json').write_text(json.dumps(env))
last=c.t(s[:,56]);idx=np.arange(N)
def observation():
    S=c.t(s)
    x,m,y=c.observe(S,last,mem,c.t(phase+.02*step/c.period))
    return S,x,m,y
def target(x):return x[:,[0,2,3,5,6,7,8,11]]
clock=time.time()
for it in range(iters):
    start=time.monotonic();buf=[];fin=[];oldr=[];fail=[]
    sd=.34-.17*it/iters
    with torch.no_grad():
        for k in range(H):
            S,x,mem,y=observation();last=S[:,56].clone()
            X=augment(net,x,ver)
            mean,value=net(X);noise=torch.randn_like(mean);action=mean+sd*noise
            u,prev,_,_,_=c.execute(S,x,y,prev,c.t(commands[idx,np.minimum(step,36)]),action)
            U=np.ascontiguousarray(u.cpu().numpy(),dtype='d');F=np.ascontiguousarray(schedule[idx,step])
            sim(N,*[a.ctypes.data for a in (pm,pd,U,F,s)])
            step+=1
            z=s[:,2]-floor[idx,np.clip((s[:,0]*20).astype(int),0,539)]
            up=1-2*(s[:,4]**2+s[:,5]**2);cross=abs(s[:,1]);vy=abs(s[:,56])
            support=np.where(s[:,73]>55,1,np.where(s[:,74]>55,2,0))
            new=(support!=0)&(foot!=support)&(step-stamp>0)&(step-stamp<61)
            touch+=new;foot=np.where(support,support,foot)
            bad=(z<.42)|(up<.48)|(cross>1.10)
            done=bad|(s[:,0]>=START+16)|(step>=300)
            reward=.3+.16*np.clip(s[:,55],-2,4)-.48*cross-.65*(1-up)-.28*vy-.20*np.maximum(0,cross+.22*vy-.55)
            reward+=new*(1.+(touch>=2)*1.4)*np.maximum(0.,1.-.34*vy)
            reward-=.28*np.maximum(0.,vy-.25)*((step>stamp+8)&(step<stamp+50))
            reward+=done*np.where(bad,-16,10)
            nxt=observation()[1]
            buf.append((X,action,-.5*noise.square().sum(1),value,c.t(reward)-.012*action.square().sum(1),c.t(~done),target(nxt)-target(x)))
            for i in np.where(done)[0]:
                fin.append(int(not bad[i]));oldr.append(step[i]);fail.append(int(cross[i]>1.1))
                print(json.dumps([it,int(i),float(phase[i]),int(stamp[i]),int(step[i]),float(s[i,0]),float(cross[i]),float(up[i]),int(touch[i]),int(not bad[i])]),file=log)
                reset(i)
            if done.any():
                ii=np.where(done)[0];mem[ii]=0;prev[ii]=0;last[ii]=c.t(s[ii,56])
        val=net(augment(net,observation()[1],ver))[1]
        X,A,lp,V,R,M,Y=[torch.stack(v) for v in zip(*buf)]
        adv=torch.zeros_like(V);tail=0
        for j in reversed(range(H)):
            tail=R[j]+.992*val*M[j]-V[j]+.992*.95*tail*M[j]
            adv[j]=tail;val=V[j]
        ret=(V+adv).flatten();adv=((adv-adv.mean())/(adv.std()+1e-7)).flatten()
        X=X.flatten(0,1);A=A.flatten(0,1);Y=Y.flatten(0,1);lp=lp.flatten()
    for e in range(4):
        for j in torch.randperm(len(X),device=device).split(768):
            mu,v=net(X[j]);new=-.5*((A[j]-mu)/sd).square().sum(1)
            ratio=torch.exp(new-lp[j]);actor=-torch.minimum(ratio*adv[j],ratio.clamp(.8,1.2)*adv[j]).mean()
            loss=actor+.012*(v-ret[j]).square().mean()+.003*mu.square().mean()
            dyn=0.
            if ver>=14:
                dyn=(net.dynamics(torch.cat((X[j,:46],A[j].tanh()),1))-Y[j]).square().mean()
                loss=loss+2*dyn
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    assert torch.isfinite(loss)
    log.flush()
    print(json.dumps(dict(iter=it+1,steps=(it+1)*N*H,elapsed=round(time.monotonic()-start,3),
        reward=R.mean().item(),episodes=len(fin),finishes=sum(fin),policy_loss=actor.item(),value_loss=(v-ret[j]).square().mean().item(),
        dynamics_mse=float(dyn.detach()) if ver>=14 else None,peak_mb=torch.cuda.max_memory_allocated()/1e6)),flush=True)
    if (it+1)%20==0 or it==iters-1:torch.save(net.state_dict(),out/f'iter-{it+1}.pt')
torch.save(net.state_dict(),out/'final.pt')
