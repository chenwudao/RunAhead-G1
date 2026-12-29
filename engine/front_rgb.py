"""Synthetic head camera for a level course. Pinhole rays, procedurally textured
ground and specular highlights. Only the quantized pixels cross into the controller.
Stabilized roll/pitch; robot self occlusion is not modelled.
"""
import numpy as np
from track import START

H,W=48,80
F=46.
PITCH=.58
y,x=np.indices((H,W),dtype='f')
v=(y+.5-H/2)/F
u=(x+.5-W/2)/F
depth=np.sin(PITCH)+v*np.cos(PITCH)
A=(np.cos(PITCH)-v*np.sin(PITCH))/depth
B=-u/depth

class RoadCamera:
    def __init__(self,r):
        self.rng=np.random.default_rng(r['appearance'])
        self.light=r['light']
        self.finish=r['pattern']
        self.zone=r['optical']  # renderer-only material layer, independent of friction magnitude
    def image(self,d):
        xyz=d.xpos[17]
        forward=d.xmat[17].reshape(3,3)[:2,0]
        c,s=forward/max(.001,np.linalg.norm(forward))
        X=xyz[0]-START+xyz[2]*(c*A-s*B)
        Y=xyz[1]+xyz[2]*(s*A+c*B)
        shade=1+.09*np.sin(.94*X+self.finish)+.04*np.sin(3.2*Y)
        seam=((X*1.6)%1<.036)|((Y*2)%1<.026)
        base=shade*(108.-seam*18)
        grain=self.rng.standard_normal((H,W),dtype='f')*4
        shine=np.maximum(0,np.cos(5*X+1.1*Y+self.finish))**12
        rgb=(base+grain)[...,None]*np.array([.99,1.,1.04],'f')
        for start,stop,intensity in self.zone:
            coverage=np.clip(np.minimum(X-start,stop-X)*12+.55+.07*np.sin(Y*13),0,1)
            alpha=(coverage*intensity)[...,None]
            film=base[...,None]*np.array([.45,.63,.8],'f')+(grain+shine*85)[...,None]
            rgb+=alpha*(film-rgb)
        stripes=(abs(abs(Y)-1.1)<.036)
        rgb[stripes]=[224,180,80]
        rgb[abs(X-16)<.05]=[30,214,152]
        return np.clip(self.light*rgb,0,255).astype('uint8')
