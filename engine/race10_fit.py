"""Tune bounded feedback gains on archived V5 states only. No new courses."""
import ctypes as C,json,time
from contact import Contact,ROOT,mj,torch,np,offsets,verify
from track import Track
from pathlib import Path
native=C.CDLL(str(ROOT/'race10_dynamics.so'))
assess=native.assess
assess.argtypes=verify.argtypes;assess.restype=None
servo=native.stabilize
servo.argtypes=[C.c_void_p]*3+[C.c_double]*2+[C.c_void_p];servo.restype=None

def run(c,initial,context,prev,params,out,h):
    assess(c.b.m._address,initial.ctypes.data,c.ptr.ctypes.data,len(c.pool),len(out),h,
      *[x.ctypes.data for x in (context,params,c.ids,c.base,c.scale,c.mat,c.net,prev,out)])
    return out
def grade(z,h):
    s,e,lo,up,peak,fail,steps,vy,cost,height,vx,com=z.T
    val=2.2*(fail==0)+steps/h*2.6-.42*peak-.35*abs(e)-cost/h-.22*abs(com)-.24*abs(e+.25*com)
    val+=.12*vx.clip(0,4)+.65*up+.9*lo+1.2*height.clip(0,.7)
    return np.nan_to_num(val,nan=-10)
def fit():
    torch.set_num_threads(1)
    rng=np.random.default_rng(10986)
    t=Track('push',0.,0);b=t.build();c=Contact(b,t,20)
    pool=[];ctx=[];old=[];tests=[]
    for path in sorted(Path('series/v9').glob('push-*-v5')):
        r=json.loads((path/'result.json').read_text())
        a=np.load(path/'motion.npz')
        i=int(np.flatnonzero(abs(a['fy_est'])>65)[0])
        d=mj.MjData(b.m);d.qpos[:]=a['qpos'][i-1];d.qvel[:]=a['qvel'][i-1];d.time=i*.02
        mj.mj_forward(b.m,d)
        u=a['ctrl'][i-1]-c.mat@np.array([a[x][i-1] for x in ('pitch','roll','flex')])-a['residual'][i-1]
        old.append((u[np.argsort(b.order)]-b.p.default_joint_angles)/b.p.action_scale)
        pool.append(d);ctx.append(c.ctx.copy());ctx[-1][4]=r['phase']
        tests.append([len(pool)-1,0,r['value'],r['width']-1,0,a['fy_est'][i]]+[0]*6)
    tests=np.array(tests,float);old=np.array(old,'f');ctx=np.array(ctx);initial=np.array([d._address for d in pool],np.uintp)
    def batch(ids,params,h):
        data=np.tile(tests[ids],(len(params),1));data[:,1]=np.repeat(np.arange(len(params)),len(ids))
        z=run(c,initial,ctx,old,np.ascontiguousarray(params),data,h)
        return grade(z,h).reshape(len(params),-1).mean(1),(z[:,5]==0).reshape(len(params),-1).sum(1)
    mu=np.zeros(30);mu[[1,3,8,9,20]]=[-.38,-.50,.11,.04,-.05]
    scale=np.array([.32,.28,.19,.31,.2,.25,.09,.09,.14,.12,.1,.12,.13,.08,.07,.07,.1,.11,.065,.06,.08,.06,.07,.18,.12,.21,.16,.17,.1,.09])
    cov=np.eye(30);best=-1e9
    for it in range(46):
        ids=rng.choice(200,30,replace=False)
        eps=rng.multivariate_normal(np.zeros(30),cov,size=16)
        props=mu+np.vstack([eps,-eps,np.zeros(30)])*scale*(.75-.010*it)
        scores,hits=batch(ids,props,53)
        idx=scores.argsort()[-7:];elite=props[idx]
        mu=.18*mu+.82*elite.mean(0)
        cov=.78*cov+.18*np.cov((elite/scale).T)+.04*np.eye(30)
        if it%3==0:
            sc,ok=batch(np.arange(200),np.array([mu,elite[-1]]),75)
            j=sc.argmax()
            if sc[j]>best:
                best=sc[j];np.save('race10_gains.npy',[mu,elite[-1]][j])
            print(it,ok,sc,best,time.time(),flush=True)
    print('held out',batch(np.arange(200,250),np.array([np.zeros(30),np.load('race10_gains.npy')]),85))
if __name__=='__main__':fit()
