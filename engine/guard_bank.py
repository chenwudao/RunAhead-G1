"""Causal observer and retargeting. Inputs exclude task identity, floor model and force commands."""
import os
import numpy as np
from track import START
from primitives import features,Library
from rt_planner import blank
from recovery import expand

class Observer:
    def __init__(self,velocity,mass):
        self.last=velocity;self.mass=mass;self.mu=1.;self.fy=0.
        self.wet=False;self.normal=0;self.struck=False;self.low=0
        self.travel=0;self.delay=0
    def update(self,sample):
        # Horizontal momentum balance, 20 ms sensor period. No simulator load inputs.
        v=sample[:2]
        self.fx,self.fy=(v-self.last)*self.mass/.02-sample[3:5]
        self.last=v.copy()
        self.travel+=.02*max(v[0],0.)
        hit=abs(self.fy)>65 and not self.struck
        self.struck=abs(self.fy)>65
        onset=False
        # A static contact only lower-bounds friction. Update under load and tangential slip.
        if sample[6]>55:
            ratio=np.clip(sample[8],.05,1.25)
            if ratio<.29 and sample[7]>.89*ratio:
                self.low+=1
                if sample[6]<145 and self.low<2:return hit,False
                if not self.wet:
                    self.wet=True;onset=True;self.mu=ratio;self.travel=0
                self.normal=0
                self.mu=.6*self.mu+.4*ratio
            elif ratio>.61:
                self.low=0
                self.normal+=1
                if self.normal>=3:self.wet=False;self.mu=min(1.,ratio)
        return hit,onset

class Bank:
    def __init__(self):
        os.environ['RT_DENSE']='1'
        os.environ.pop('RT_SURFACE',None)
        self.lib=Library()
        self.last={}
        # Sagittal mirror of left/right limbs, including the half-cycle shift.
        order=[6,7,8,9,10,11,0,1,2,3,4,5,12,17,18,19,20,13,14,15,16]
        signs=np.array([1,-1,-1,1,1,-1]*2+[-1]+[1,-1,-1,1]*2)
        for group in ('impact','balance'):
            X,S,I=self.lib.parts[group]
            F=X.copy();F[:,[0,1,2,5,7,9,11,13,-1]]*=-1
            F[:,14:35]=X[:,14:35][:,order]*signs
            F[:,35:56]=X[:,35:56][:,order]*signs
            V=S.copy();V[:,:,[1,2,4]]*=-1
            V[:,:,6:]=S[:,:,6:][:,:,order]*signs
            self.lib.parts[group]=(np.vstack([X,F]),np.vstack([S,V]),np.r_[I,-I-1])
    def lookup(self,b,kind,load=0.,distance=0.,mu=1.,blend=True):
        X,S,I=self.lib.parts[kind]
        phase=b.phase+b.d.time/b.p.get_total_time()
        key=features(b.d.qpos,b.d.qvel,phase,0.,load)
        diff=X-key
        if kind=='wet':
            # Replace the unknown entrance coordinate by travel since first measured slip.
            diff[:,-2]=.42*(X[:,-2]-distance)
        if kind=='impact':
            diff[:,-1]*=1.5
        d=np.sum(diff**2,axis=1)
        if not blend or kind=='launch':
            j=int(d.argmin())
            return S[j].copy(),dict(ids=[int(I[j])],weights=[1.],dist=float(np.sqrt(d[j])),rate=1.)
        idx=np.argpartition(d,5)[:5]
        idx=idx[np.argsort(d[idx])]
        temp=.018+.08*min(1,d[idx[0]])
        weight=np.exp(-(d[idx]-d[idx[0]])/temp)
        weight/=weight.sum()
        # Align phases on a circle, then resample time using observed stride speed.
        rate=np.clip(1+.035*(key[8]-X[idx,8]),.945,1.055)
        angle=np.arctan2(key[1],key[0])-np.arctan2(X[idx,1],X[idx,0])
        phase_shift=np.clip(np.arctan2(np.sin(angle),np.cos(angle))*b.p.get_total_time()/(.02*2*np.pi),-1.4,1.4)
        coord=np.clip(np.arange(S.shape[1])[None,:]*rate[:,None]+phase_shift[:,None],0,S.shape[1]-1)
        a=coord.astype(int);alpha=(coord-a)[:,:,None]
        pieces=S[idx[:,None],a]*(1-alpha)+S[idx[:,None],np.minimum(a+1,S.shape[1]-1)]*alpha
        seq=np.einsum('i,ijk->jk',weight,pieces)
        ref=weight@X[idx]
        ey=(key[2]-ref[2])*.5;ev=key[9]-ref[9]
        err=np.clip(.45*ey+.17*ev,-.17,.17)
        fade=np.exp(-np.arange(len(seq))/8)
        # Shift stance laterally and shorten the stride if friction drops.
        seq[:,1]-=fade*err
        seq[:,2]-=fade*1.35*err
        seq[:,4]+=fade*np.clip(.09*ev+.08*ey,-.085,.085)
        seq[:,5]+=fade*np.clip((ref[3]-key[3])*.05,-.08,.08)
        if kind=='impact':
            # A small countersteer. Blend it out rather than applying a step change.
            seq[:,2]-=fade*np.clip(load/1400,-.27,.27)
            seq[:,1]-=fade*np.clip(load/1900,-.19,.19)
        if kind=='wet':
            seq=traction(seq,mu,.19,.14)
        seq[:,0]=seq[:,0].clip(1.9,3.7);seq[:,1:3]=seq[:,1:3].clip(-.75,.75)
        return seq,dict(ids=I[idx].tolist(),weights=weight.tolist(),dist=float(np.sqrt(d[idx[0]])),
              rate=float(weight@rate),phase=float(weight@phase_shift),correction=float(err))

def traction(seq,mu,pitch=.16,flex=.12):
    # As grip decreases, narrow the stance and redirect the ankle target.
    mix=np.clip((.43-mu)/.29,0,1)
    a=seq.copy()
    a[:,0]=(1-mix)*seq[:,0]+3.7*mix
    a[:,1:]*=1-.80*mix
    a[:,3]+=pitch*mix;a[:,5]+=flex*mix
    a[:,7]-=.16*mix;a[:,13]+=.16*mix
    a[:,10]-=.15*mix;a[:,16]-=.15*mix
    return a

def worlds(mu,force,multi):
    # Uncertainty grows with traction. No future change point or pulse length is known.
    if not multi:return [(mu,force,3 if force else 0)]*3
    return [(max(.05,mu*.77),force*.90,1 if force else 0),
            (mu,force,3 if force else 0),
            (min(1.2,mu*1.18),force*1.08,6 if force else 0)]
