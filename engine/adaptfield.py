"""Select on independent development scenes before any test generation."""
from expedition import *
from residual import *
from pathlib import Path
import random,sys,ctypes as C,torch
from collections import Counter
sim=C.CDLL(str(ROOT/'fleet.so')).fleet
sim.argtypes=[C.c_int]+[C.c_void_p]*5;sim.restype=None
ver=int(sys.argv[1]);g=random.Random(98450+ver)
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
    records=[]
    for i in range(280):
        old=s.copy()
        S=c.t(s)
        x,mem,yaw=c.observe(S,last,mem,phase+.02*i/c.period)
        last=S[:,56].clone()
        a,_=net(augment(net,x,ver))
        u,prev,*_=c.execute(S,x,yaw,prev,cmd[:,min(i,36)],a)
        U=np.ascontiguousarray(u.cpu().numpy(),dtype='d');F=np.ascontiguousarray(schedule[:,i])
        sim(N,*[a.ctypes.data for a in (pm,pd,U,F,s)])
        mask=(stat==0)&(F==0)
        records.append(np.c_[np.arange(N),old[:,:55],U,s[:,:55]][mask])
        z=s[:,2]-floor[np.arange(N),np.clip((s[:,0]*20).astype(int),0,539)]
        up=1-2*(s[:,4]**2+s[:,5]**2)
        dur+=stat==0
        stat=np.where(stat!=0,stat,np.where((z<.42)|(up<.48),1,np.where(abs(s[:,1])>1.1,2,np.where(s[:,0]>=START+16,3,0))))
        if np.all(stat):break
    return np.concatenate(records)
from forecast import Forecast
from scipy.spatial.transform import Rotation as R
net.load_state_dict(torch.load(ROOT/f'ppo{ver}.pt',weights_only=True,map_location='cuda'))
raw=test();ix=raw[:,0];s=raw[:,1:56];u=raw[:,56:77];t=raw[:,77:]
w=Forecast(b);model=w.model
if ver>=15:
    update=torch.load(ROOT/'adapt14.pt',weights_only=True,map_location='cuda')
    model.load_state_dict(update,strict=False)
def rotation(x):return R.from_quat(x[:,[4,5,6,3]])
q=rotation(s);yaw=R.from_euler('z',q.as_euler('xyz')[:,2]);inv=yaw.inv()
def pad(x):
    v=np.zeros((len(x),29));v[:,w.j]=x;return v
feat=np.c_[s[:,2],(inv*q).as_matrix()[:,:2,:].reshape(-1,6),inv.apply(s[:,28:31]),s[:,31:34],pad(s[:,7:28]),pad(s[:,34:55])]
# Match the exact local-frame basis order used by batched.Batch.step.
feat[:,1:7]=(inv*q).as_matrix()[:,:,:2].reshape(-1,6)
target=np.c_[inv.apply(t[:,28:31]-s[:,28:31]),t[:,31:34]-s[:,31:34],pad(t[:,34:55]-s[:,34:55]),
 inv.apply(t[:,:3]-s[:,:3]-.02*t[:,28:31]),(q.inv()*rotation(t)).as_rotvec()-.02*t[:,31:34],pad(t[:,7:28]-s[:,7:28]-.02*t[:,34:55])]
xi=np.zeros((len(s),33));xi[:,0]=1.
X,A,I,Y=map(c.t,(feat/w.in_scale,pad((u-w.default[w.j])/w.scale[w.j]),(xi-w.x0)/w.xs,target/w.out_scale))
assert torch.isfinite(Y).all()
torch.manual_seed(777+ver)
for name,p in model.named_parameters():p.requires_grad_(name.startswith('mlp.net.6.'))
params=[p for p in model.parameters() if p.requires_grad];assert len(params)==2
opt=torch.optim.AdamW(params,lr=.000025)
train=torch.tensor(np.where(ix<64)[0],device='cuda');val=torch.tensor(np.where(ix>=64)[0],device='cuda')
print('training/validation samples',len(train),len(val),'head parameters',sum(p.numel() for p in params))
def loss(j):return ((model(X[j],A[j],I[j])-Y[j])**2).mean()
best=float('inf')
for epoch in range(9):
    if epoch:
        for j in train[torch.randperm(len(train),device='cuda')].split(512):
            opt.zero_grad();obj=loss(j);obj.backward();opt.step()
    with torch.no_grad():
        mse=loss(val).item()
        print(epoch,mse,flush=True)
        if mse<best:
            best=mse
            torch.save({k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},ROOT/f'adapt{ver}.pt')
