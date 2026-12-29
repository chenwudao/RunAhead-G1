"""Select on independent development scenes before any test generation."""
from expedition import *
from residual import *
from pathlib import Path
import random,sys,ctypes as C,torch
from collections import Counter
sim=C.CDLL(str(ROOT/'fleet.so')).fleet
sim.argtypes=[C.c_int]+[C.c_void_p]*5;sim.restype=None
ver=int(sys.argv[1]);g=random.Random(72100+ver)
torch.set_num_threads(1)
N=80;b=G1();c=Control(b,'cuda');net=Actor().cuda()
env=[sample(g,ver,i) for i in range(N)]
models=[model(r,b) for r in env];pm=np.array([m._address for m in models],np.uintp)
schedule=np.array([[force(r,i) for i in range(280)] for r in env],float)
phase=c.t([r['phase'] for r in env]);cmd=np.zeros((N,37,27));cmd[:,-1,0]=3.7
floor=np.zeros((N,540))
for i,r in enumerate(env):
    cmd[i,:36]=c.launch(r['phase']);floor[i]=[elevation(r,k*.05) for k in range(540)]
cmd=c.t(cmd)
@torch.inference_mode()
def test():
    ds=[init(m,b) for m in models];pd=np.array([d._address for d in ds],np.uintp)
    s=np.zeros((N,76))
    for j,d in enumerate(ds):
        s[j,:28]=d.qpos[:28];s[j,28:55]=d.qvel[:27];s[j,55:58]=d.subtree_linvel[1]
        s[j,67:73]=d.xpos[[7,13]].ravel()
    mem=torch.zeros(N,device='cuda');last=c.t(s[:,56]);prev=torch.zeros(N,21,device='cuda')
    stat=np.zeros(N,int);dur=np.zeros(N)
    for i in range(280):
        S=c.t(s)
        x,mem,yaw=c.observe(S,last,mem,phase+.02*i/c.period)
        last=S[:,56].clone()
        a,_=net(augment(net,x,ver))
        u,prev,*_=c.execute(S,x,yaw,prev,cmd[:,min(i,36)],a)
        U=np.ascontiguousarray(u.cpu().numpy(),dtype='d');F=np.ascontiguousarray(schedule[:,i])
        sim(N,*[a.ctypes.data for a in (pm,pd,U,F,s)])
        z=s[:,2]-floor[np.arange(N),np.clip((s[:,0]*20).astype(int),0,539)]
        up=1-2*(s[:,4]**2+s[:,5]**2)
        dur+=stat==0
        stat=np.where(stat!=0,stat,np.where((z<.42)|(up<.48),1,np.where(abs(s[:,1])>1.1,2,np.where(s[:,0]>=START+16,3,0))))
        if np.all(stat):break
    return [int(sum(stat==3)),int(-sum(stat==1)),round(-dur[stat==3].mean(),2) if (stat==3).any() else -300]
out=Path('training')/f'v{ver}';best=None
for f in sorted(out.glob('iter-*.pt'),key=lambda p:int(p.stem[5:])):
    if int(f.stem[5:])%80 and int(f.stem[5:])!=int(sys.argv[2]):continue
    net.load_state_dict(torch.load(f,map_location='cuda',weights_only=True))
    score=test()
    print(f,score,flush=True)
    if best is None or score>best:best=score;pick=f
print('chosen',pick,best,flush=True)
if len(sys.argv)<4:(ROOT/f'ppo{ver}.pt').write_bytes(pick.read_bytes())
