"""Frozen feedback-command segments, not joint-state playback.
Retrieve by phase, measured state and terrain. No seed or disturbance clock in keys.
"""
from pathlib import Path
import numpy as np
import json
import os
from runner import ROOT
from track import START

L=36
def features(q,v,phase,rel,force):
    angle=phase*2*np.pi
    return np.r_[np.cos(angle)*2,np.sin(angle)*2,q[1]*2,q[2]*5,q[3:7]*4,
                 v[:3],v[3:6]*.14,q[7:]*.45,v[6:]*.025,rel,force*.003]

class Library:
    def __init__(self):
        self.parts={}
        with np.load(ROOT/('motions_dense.npz' if os.getenv('RT_DENSE')=='1' else 'motions_rt.npz')) as f:
            for name in ('launch','wet','impact','balance'):
                self.parts[name]=tuple(f[name+'_'+k] for k in ('features','seq','uid'))
        if os.getenv('RT_SURFACE')=='1':
            names=json.loads((ROOT/'motions_dense.json').read_text())
            mask=[names[i][0].startswith('wet-') for i in self.parts['launch'][2]]
            self.parts['launch_wet']=tuple(values[mask] for values in self.parts['launch'])
    def lookup(self,b,t,kind,force=0.):
        if kind=='launch' and 'launch_wet' in self.parts and t.name=='wet' and t.value<.17:
            kind='launch_wet'
        f,seq,uid=self.parts[kind]
        phase=b.phase+b.d.time/b.p.get_total_time()
        key=features(b.d.qpos,b.d.qvel,phase,b.d.qpos[0]-START-t.entry if kind=='wet' else 0.,force)
        err=np.sum((key-f)**2,axis=1)
        i=int(err.argmin())
        return float(np.sqrt(err[i])),seq[i].copy(),int(uid[i])

def build(dense=False):
    from track import Track
    b=Track('push',560,305).build()
    period=b.p.get_total_time()
    store={name:[] for name in ('launch','wet','impact','balance')}
    audit=[]
    for file in sorted((ROOT/'final_v3').glob('*-max/result.json')):
        r=json.loads(file.read_text())
        if r['status']!='finish':continue
        a=dict(np.load(file.parent/'motion.npz'))
        plans=json.loads((file.parent/'plans.json').read_text())
        actions=np.column_stack([a[x] for x in ('cmd','turn','side','pitch','roll','flex','residual')])
        def add(kind,i,force,length):
            q=a['qpos'][i-1] if i else a['q0']
            v=a['qvel'][i-1] if i else np.asarray(b.p.get_valid_ic_vel())[np.r_[np.arange(6),np.array(b.order)+6]]
            key=features(q,v,r['phase']+i*.02/period,q[0]-START-r['entry'] if kind=='wet' else 0.,force)
            block=np.zeros((L,27));block[:,0]=3.7
            block[:length]=actions[i:i+length]
            store[kind].append((key,block,len(audit)))
            audit.append([r['path'],kind,int(i),length])
        if r['name']=='push' or (dense and r['name']=='wet' and r['value']==.14):
            add('launch',0,0.,10)
        if r['name']=='wet' and r['value']==.14:
            for i in range(20,min(160,len(actions)-L),1 if dense else 2):
                add('wet',i,0.,L)
        if r['name']=='push':
            k=np.nonzero(a['force'])[0][0]+1
            add('impact',k,a['force'][k-1],L)
            for i in range(k+1,min(k+79,len(actions)-L)):
                add('balance',i,0.,L)
    data={}
    for name,items in store.items():
        for col,values in zip(('features','seq','uid'),zip(*items)):data[name+'_'+col]=np.asarray(values)
        print(name,len(items))
    name='motions_dense' if dense else 'motions_rt'
    np.savez_compressed(ROOT/(name+'.npz'),**data)
    (ROOT/(name+'.json')).write_text(json.dumps(audit))
if __name__=='__main__':
    import sys
    build('--dense' in sys.argv)
