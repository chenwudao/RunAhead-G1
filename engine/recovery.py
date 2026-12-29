"""Online shooting in contact space. The planner reads no future disturbances."""
import numpy as np
from step_physics import StepSim,contacts
from joint import NOM
from track import LENGTH

def landing(r,slip):
    # First usable landing after transients. Plan in metres relative to the
    # predicted pelvis; for a lateral shock, step toward the displaced capture point.
    feet=r[:,12:].reshape(-1,4,7)
    ok=(feet[:,:,0]>.045)&(feet[:,:,0]<.46)
    slot=ok.argmax(1)
    ev=feet[np.arange(len(feet)),slot]
    side=np.where(ev[:,1]==1,1.,-1.)
    dx=np.clip(.18+.07*(r[:,10]-3.4),.06,.26)
    dy=side*.075+np.clip(.21*ev[:,6]+.19*ev[:,5],-.36,.36)
    if slip:
        dx=np.clip(.11+.035*(r[:,10]-3.4),.04,.18)
        dy=.065*side+np.clip(.1*ev[:,6],-.12,.12)
    tx=ev[:,4]+dx
    ty=np.clip(ev[:,5]+dy,-1.04,1.04)
    error=np.where(ok.any(1),np.hypot(ev[:,2]-tx,ev[:,3]-ty),.38)
    target=np.column_stack([ev[:,:2],tx,ty,ev[:,2:4],error])
    target[~ok.any(1)]=0.
    return error,target

def cost(r,H,slip=False):
    s,e,z,u,edge,flag,k,vy,area,alt,vx=r[:,:11].T
    dead=(flag==1)|(flag==2)
    err,target=landing(r,slip)
    score=np.minimum(s,LENGTH)+np.where(flag==3,(H-k)*.074,0.)
    score-=dead*(35+(H-k)*.34)
    score-=.18*area+2.5*np.maximum(.59-z,0)+3.3*np.maximum(.84-u,0)
    score-=.4*edge+3*np.maximum(edge-.83,0)
    score-=(.2 if slip else .64)*abs(e+.20*vy)+(.14 if slip else .42)*abs(vy)
    score-=.85*err
    return score,target

def expand(u):
    # Convert desired changes of stride, width and leg loading to asymmetric PD
    # target corrections. The realised landing is scored after full contact rollout.
    a=np.zeros((*u.shape[:-1],27))
    a[...,:6]=u[...,:6]
    for leg,sign in enumerate((1,-1)):
        j=6+6*leg
        a[...,j]=-sign*u[...,6]-.45*sign*u[...,8]
        a[...,j+1]=sign*u[...,7]
        a[...,j+2]=sign*u[...,9]
        a[...,j+3]=sign*u[...,8]
        a[...,j+4]=-.45*sign*u[...,8]+u[...,10]
        a[...,j+5]=u[...,11]
        a[...,19+leg*4]=sign*u[...,12]
        a[...,20+leg*4]=sign*u[...,13]
    return a

def recover(c,persist,warm,rng,H=33,rounds=3,n=48,slip=False):
    b=c.b
    sign=np.sign(b.d.xfrc_applied[16,1] or (b.d.qvel[1]+.65*b.d.qpos[1])) or 1.
    # Each knot spans 100 ms. After release, the tail returns to the running policy.
    K=4
    scale=np.array([.60,.44,.48,.20,.22,.19,.20,.22,.13,.21,.14,.14,.38,.30])
    if slip:scale*=.54
    bound=np.array([3.7,.75,.75,.48,.58,.5,.42,.46,.32,.50,.35,.35,.85,.70])
    x=np.zeros((n,K,14))
    x[:,:,0]=3.55
    if not slip:
        x[:,:3,1:3]=-.45*sign
        x[:,:2,3]=.22
        x[:,:2,4]=.18*sign
        x[:,:2,12]=.28*sign
    x+=rng.standard_normal(x.shape)*scale
    x[:n//4,:,6:]=0
    x[0]=0;x[0,:,0]=3.7
    x[1]=0;x[1,:,0]=3.6;x[1,:2,1:6]=[-.65*sign,-.55*sign,.35,.28*sign,.06]
    if warm is not None:x[2]=warm
    best=None
    history=[]
    for j in range(rounds):
        x=np.clip(x,-bound,bound);x[:,:,0]=np.maximum(x[:,:,0],1.9)
        plans=np.zeros((n,H,27));plans[:,:,0]=3.7
        plans[:,:K*5]=np.repeat(expand(x),5,axis=1)
        r=c.evaluate(plans,persist)
        score,foot=cost(r,H,slip)
        score-=.06*np.mean(np.sum(x[:,:,3:]**2,axis=2),axis=1)
        order=np.argsort(-score);i=order[0]
        history.append([int(n),float(score[i]),int(r[i,5]),float(r[i,4])])
        best=(x[i].copy(),plans[i].copy(),r[i].copy(),foot[i].copy())
        if not r[i,5] and r[i,4]<.76 and r[i,3]>.76 and abs(r[i,7])<.9:break
        elite=x[order[:max(4,n//8)]]
        x=elite[rng.integers(len(elite),size=n)].copy()
        x[:n//3]=elite.mean(axis=0)
        x+=rng.normal(size=x.shape)*scale*(.62**(j+1))
        x[:len(elite)]=elite
    return (*best,history)

if __name__=='__main__':
    from probe_step import restore
    from joint import bench_cases,torch
    from step_physics import execute
    torch.set_num_threads(1)
    with torch.inference_mode():
        for t in list(bench_cases())[22:24]+list(bench_cases())[-2:]:
            b=t.build();restore(t.seed,t,b)
            c=StepSim(b,t);rng=np.random.default_rng(39);warm=None
            for k in range(12):
                x,plan,r,foot,hist=recover(c,4 if k==0 else 0,warm,rng)
                warm=np.vstack([x[1:],np.r_[3.7,np.zeros(13)]])
                for a in plan[:5]:
                    execute(b,t,a,t.force(round(b.d.time*50)),[])
                s,e,z,u=t.metrics(b)
                print(t.seed,k,*np.round([e,z,u,b.d.qvel[1],r[1],r[5],r[6],r[7]],2),len(hist),flush=True)
                if abs(e)>1.1 or z<.42 or u<.48:break
