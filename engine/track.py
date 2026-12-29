"""Physical scenes and navigation in course coordinates. SI units."""
from math import atan2, sin, cos, pi, tan, radians
from runner import G1, SIM, np, mj

LENGTH = 16.
WIDTH = 1.10  # half-width
NAMES = ['bend','wet','slope','push']
START = 1.5831046104431152
def clip(x,lim):return max(-lim,min(lim,x))

class Track:
    def __init__(self,name,value,seed):
        self.name,self.value,self.seed=name,value,seed
        rng=np.random.default_rng(seed)
        self.phase=float(rng.uniform(.596,.655))
        self.entry=float(rng.uniform(4.6,5.4))
        self.hit=int(rng.integers(80,104))
        self.radius=value if name=='bend' else 0
        self.pitch=radians(value) if name=='slope' else 0
        self.angle=pi/2
        self.wet_end=self.entry+5
    def build(self):
        spec=mj.MjSpec.from_file(str(SIM/'robots/g1/g1_21j_basic_scene.xml'))
        if self.name in ('wet','slope'):
            floor=spec.geom('floor')
            floor.conaffinity=floor.contype=0
            floor.rgba=[0,0,0,0]
            floor.material=''
            def slab(name,x0,x1,theta,mu,color):
                half=(x1-x0)/2
                h=.08
                spec.worldbody.add_geom(name=name,type=mj.mjtGeom.mjGEOM_BOX,
                    pos=[START+x0+half*cos(theta)+h*sin(theta),0,half*sin(theta)-h*cos(theta)],
                    quat=[cos(theta/2),0,-sin(theta/2),0],size=[half,6,h],
                    priority=2,friction=[mu,.005,.0001],rgba=color)
            dry=[.19,.26,.33,1]
            slab('approach',-10,self.entry,0,1,dry)
            if self.name=='wet':
                slab('ice',self.entry,self.wet_end,0,self.value,[.06,.41,.66,1])
                slab('exit',self.wet_end,40,0,1,dry)
            else:
                slab('ramp',self.entry,40,self.pitch,1,[.33,.30,.23,1])
        b=G1(spec.compile())
        b.reset(self.phase)
        return b
    def center(self,s):
        a=s-self.entry
        if self.radius and a>0:
            u=min(a/self.radius,self.angle)
            more=max(0,a-self.radius*self.angle)
            return START+self.entry+self.radius*sin(u),self.radius*(1-cos(u))+more,0.,u
        if self.pitch and a>0:return START+self.entry+a*cos(self.pitch),0.,a*sin(self.pitch),0.
        return START+s,0.,0.,0.
    def pose(self,x,y):
        a=x-START-self.entry
        if self.radius and a>0:
            if y>=self.radius:return self.entry+self.radius*self.angle+y-self.radius,self.radius-a,pi/2
            angle=atan2(a,self.radius-y)
            return self.entry+self.radius*angle,self.radius-np.hypot(a,self.radius-y),angle
        return (self.entry+a/cos(self.pitch) if a>0 else x-START),y,0.
    def height(self,x):return max(0,x-START-self.entry)*tan(self.pitch)
    def metrics(self,b):
        x,y,z=b.d.qpos[:3]
        s,e,th=self.pose(x,y)
        return float(s),float(e),float(z-self.height(x)),float(b.upright())
    def nav(self,b,v):
        s,e,theta=self.pose(*b.d.qpos[:2])
        # Point the base along the track. Anticipate rotation and correct lateral drift.
        w,x,y,z=b.d.qpos[3:7]
        heading=atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        target=self.center(s+.9)[3]
        delta=target-heading
        ff=v/self.radius if self.radius and 0<target<self.angle else 0
        return clip(ff+2.1*atan2(sin(delta),cos(delta))-.65*e,.75)
    def force(self,i):
        return self.value if self.name=='push' and self.hit<=i<self.hit+5 else 0.
    def friction(self,x):
        return self.value if self.name=='wet' and self.entry<=x-START<self.wet_end else 1.

def end(m):
    s,e,z,up=m
    if not np.isfinite(m).all():raise FloatingPointError(m)
    if z<.42 or up<.48:return 'fall'
    if abs(e)>WIDTH:return 'off'
    if s>=LENGTH:return 'finish'
    return ''

def advance(b,track,v,force=0.):
    yaw=track.nav(b,v)
    b.d.xfrc_applied[b.m.body('torso_link').id,1]=force
    b.step(b.p.policy(b.obs(v,yaw))[0].numpy())
    return yaw

if __name__=='__main__':
    from runner import torch
    torch.set_num_threads(1)
    with torch.inference_mode():
        for name,values in zip(NAMES,[[3,4,5,6],[.06,.14,.22,.3],[5,9,13,17],[180,300,420,540]]):
            for value in values:
                track=Track(name,value,42)
                b=track.build()
                row=[]
                for speed in [3.7,3.1,2.5]:
                    b.reset(track.phase)
                    peak=0
                    for i in range(400):
                        v=max(speed,3.5-max(0,i-40)*.02)
                        advance(b,track,v,track.force(i))
                        m=track.metrics(b);peak=max(peak,abs(m[1]))
                        if end(m):break
                    row.append((end(m),round(m[0],2),round(peak,2)))
                print(name,value,row,flush=True)
