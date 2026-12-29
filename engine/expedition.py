"""Plant-only generator. The actor receives neither the specification nor scheduled events."""
from runner import G1,SIM,mj,np
from track import START
import copy,math
def sample(g,ver,i,train=False):
    groups={11:['push','persistent','wet','push','dry','persistent'],
            12:['load','swing','load','swing','persistent','wet'],
            13:['hill','ridge','wet','load','swing','persistent'],
            14:['mixed','hill','swing','wet','persistent','ridge'],
            15:['mixed','mixed','persistent','swing','ridge','wet','push','hill','load','mixed']}
    name=g.choice(groups[ver]) if train else groups[ver][i%len(groups[ver])]
    U=g.uniform
    dynamic=name in ('mixed','swing')
    load=dynamic or name=='load'
    hill=name in ('hill','mixed','ridge')
    wet=name in ('wet','mixed')
    push=name not in ('wet','dry')
    mass=U(.5,3.0) if load else 0.
    sign=g.choice([-1,1])
    width=g.randint(5,8) if name in ('persistent','mixed') else g.randint(3,7)
    force=sign*(g.choice([560.,U(365,610)]) if name in ('push','persistent') else U(240,510))
    if train:
        force*=U(.55,1.15)
    hit=g.randint(52,118)
    pulses=[[hit,width,force]] if push else []
    if name=='mixed':pulses.append([hit+g.randint(16,33),g.randint(3,5),-sign*U(90,260)])
    grade=g.choice([-1,1])*U(2,6) if hill else 0.
    entry=U(3.6,6.1);length=U(3.,5.2)
    strips=[]
    x=entry;z=0.
    for j in range(3):
        angle=math.radians(grade)*([1,-1,.5][j] if name=='ridge' else [1,0,-1][j])
        dx=length/3
        strips.append([x,x+dx,z,angle])
        z+=dx*math.tan(angle);x+=dx
    return dict(name=name,phase=U(.595,.655),mass=mass,offset=U(-.17,.17) if load else 0.,dynamic=dynamic,
      spring=U(45,125),damp=U(3,12),entry=entry,length=length,grade=grade,
      mu=U(.115,.26) if wet else 1.,wet=wet,pulses=pulses,
      strips=[[-12.,entry,0.,0.]]+strips+[[x,45.,z,0.]],appearance=g.randrange(2**32),light=U(.72,1.33),
      pattern=U(0,6),optical=[[entry+U(-.3,.3),x+U(-.3,.3),U(.6,1.)]] if wet and g.random()<.75 else [])
def elevation(r,x):
    for a,b,z,t in r['strips']:
        if x-START<b:return z+(x-START-a)*math.tan(t)
    return 0.
def force(r,i):return sum(f for start,d,f in r['pulses'] if start<=i<start+d)
def model(r,ref):
    spec=mj.MjSpec.from_file(str(SIM/'robots/g1/g1_21j_basic_scene.xml'))
    if r['mass']:
        cargo=spec.body('torso_link').add_body(name='pack',pos=[-.16,r['offset'],.20])
        cargo.add_geom(type=mj.mjtGeom.mjGEOM_BOX,size=[.07,.105,.12],mass=r['mass'],contype=0,conaffinity=0)
        if r['dynamic']:
            cargo.add_joint(name='sway',type=mj.mjtJoint.mjJNT_SLIDE,axis=[0.,1.,0.],
                     limited=True,range=[-.15,.15],stiffness=r['spring'],damping=r['damp'])
    if r['grade'] or r['wet']:
        floor=spec.geom('floor');floor.contype=floor.conaffinity=0
        for j,(a,b,z,t) in enumerate(r['strips']):
            h=.08;mu=r['mu'] if 0<j<4 else 1.
            spec.worldbody.add_geom(name=f'strip{j}',type=mj.mjtGeom.mjGEOM_BOX,
                pos=[START+(a+b)*.5+h*math.sin(t),0,z+.5*(b-a)*math.tan(t)-h*math.cos(t)],
                quat=[math.cos(t/2),0,-math.sin(t/2),0],size=[.5*(b-a)/math.cos(t),6,h],
                priority=2,friction=[mu,.005,.0001])
    m=spec.compile()
    assert [m.joint(i+1).name for i in range(21)]==ref.names
    assert m.body(16).name=='torso_link' and m.nq==28+int(r['dynamic'])
    m.actuator_gainprm[:]=ref.m.actuator_gainprm
    m.actuator_biasprm[:]=ref.m.actuator_biasprm
    return m
def init(m,ref):
    d=mj.MjData(m);d.qpos[:28]=ref.d.qpos;d.qvel[:27]=ref.d.qvel
    mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
    return d
