"""RGB-only warning, centroidal angular momentum feedback and cross-step targets."""
from track import mj,np

class Vision:
    def __init__(self):
        self.distance=99.
        self.score=0.
        self.count=0
        self.active=False
        self.hold=0
    def update(self,img,height,speed):
        self.distance=max(-5,self.distance-.02*max(speed,0))
        if img is not None:
            roi=img[:,34:46].astype('f')
            chroma=(roi[:,:,2]-roi[:,:,0])/(roi.sum(axis=2)+1.)
            mask=(chroma>.071)&(roi[:,:,1]>=roi[:,:,0])&(roi[:,:,2]>=roi[:,:,1])
            rows=mask.mean(axis=1)
            quality=np.convolve(rows,np.ones(4)/4,mode='valid')
            self.score=float(quality.max())
            if self.score>.69:
                k=np.flatnonzero(quality>.69)[-1]+3
                self.distance=height/np.tan(.58+np.arctan((k+.5-24)/46))
                self.count+=1
            else:self.count=0
        if self.count>=2 and self.distance<1.35:self.hold=15
        self.active=self.hold>0
        self.hold=max(0,self.hold-1)
        return self.active

def momentum(b):
    # Reconstruct centroidal angular momentum and both arm subtrees from proprioception.
    m,d=b.m,b.d
    mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d);mj.mj_subtreeVel(m,d)
    com=d.subtree_com[1];vel=d.subtree_linvel[1]
    arms=np.zeros(3)
    for i in (18,33):
        arms+=d.subtree_angmom[i]+np.cross(d.subtree_com[i]-com,(d.subtree_linvel[i]-vel)*m.body_subtreemass[i])
    return np.r_[d.subtree_angmom[1],arms,vel,d.xpos[7],d.xpos[13]]

def step_reference(seq,b,L,force,amplitude=1.):
    # Roll momentum about COM. Accelerating the arms in the direction of the
    # residual roll transfers angular momentum away from the torso.
    lat=L[7]+.047*force/38.79
    e=b.d.qpos[1]
    cp=lat*.265+.16*e
    side=np.sign(cp) or 1.
    danger=np.clip((abs(cp)-.065)/.23,0.,1.)
    h=np.arange(len(seq))
    roll=np.clip(.022*(L[0]-L[3])-.024*L[3]+.055*b.d.qvel[3],-.38,.38)
    yaw=np.clip(.012*(L[2]-L[5])-.018*L[5],-.23,.23)
    wave=np.exp(-h/6.)-.48*np.exp(-((h-8.)/4)**2)
    y=seq.copy()
    for arm,sign in ((19,1),(23,-1)):
        y[:,arm+1]+=amplitude*roll*wave
        y[:,arm]+=amplitude*sign*yaw*wave
        y[:,arm+3]+=amplitude*.22*danger*wave
    # Choose the inside leg to pass the outside support foot along the
    # disturbance axis; lift and bring it forward, then reopen the stance.
    leg=1 if side>0 else 0
    foot=L[9+3*leg:12+3*leg]
    support=L[12-3*leg:15-3*leg]
    delay=0 if foot[2]>.13 else 4
    width=np.clip(side*(support[1]-foot[1])+.12+abs(cp)*.25,.10,.54)
    capture=np.clip(e+cp+.06*side,-1.04,1.04)
    swing=np.clip(side*(capture-foot[1])/.64,.05,.66)
    scale=amplitude*danger
    rise=np.clip((h-delay+2)/3,0,1)*np.clip((delay+12-h)/5,0,1)
    lift=np.exp(-((h-delay-2)/3.)**2)
    base=6+6*leg
    y[:,base+1]+=scale*side*rise*min(.58,.55*swing+.45*width/.68)
    y[:,base]-=scale*.30*lift
    y[:,base+3]+=scale*.40*lift
    y[:,base+4]-=scale*.18*lift
    y[:,base+2]-=scale*.11*side*rise
    y[:,base+5]-=scale*.13*side*rise
    # Reopen the opposite leg after crossing, then take a shorter stabilizing step.
    second=6+6*(1-leg)
    release=np.maximum(0.,1.-abs(h-delay-13.)/6.)
    settle=np.maximum(0.,1.-abs(h-delay-21.)/6.)
    y[:,second+1]+=scale*side*.19*release
    y[:,second]-=scale*.13*release
    y[:,second+3]+=scale*.19*release
    y[:,base+1]-=scale*side*.10*settle
    y[:,base+3]+=scale*.10*settle
    y[:,2]=np.clip(y[:,2]-.18*scale*side*rise,-.75,.75)
    return y,[float(leg+1),float(capture),float(scale),float(roll),float(yaw),float(cp)]
