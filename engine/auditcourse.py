"""Reintegrate every stored controller trajectory, compare casewise, archive logs."""
from pathlib import Path
import json,zipfile,hashlib,sys,csv,math
from collections import Counter
import numpy as np
from fielddiagnose import audit,G1
root=Path(sys.argv[1]).resolve()
def load(f):return json.loads(f.read_text())
cases=load(root/'cases.json');lock=load(root/'freeze.json');arms=lock['arms']
arms=['full','stock','physics','no_ppo','no_mpc','bank'];ref=G1();rows=[];q0={};metrics={}
for mode in arms:
    scores=[]
    for c in cases:
        path=root/mode/(c['id']+'-v15')
        check=path/'review.json'
        if not check.exists():check.write_text(json.dumps(audit(c,path,ref)))
        a=load(check);r=load(path/'result.json');p=load(path/'plans.json')
        trace=np.load(path/'trace.npz');start=trace['q0']
        assert np.array_equal(q0.setdefault(c['id'],start),start)
        assert a['error']<1e-8
        if mode in ['bank','no_mpc']:assert len(p)==0
        if mode in ['bank','no_ppo']:assert a['delta']==0
        else:assert a['delta']>0
        row=dict(id=c['id'],scene=c['name'],arm=mode,status=r['status'],time=r['sec'],rtf=r['rtf'],
           raw_gap_ms=1000*(r['raw']-r['wall']),clock_pass=int(abs(r['raw']-r['wall'])<.02),max_tick_gap_ms=a['gap'],accepted=sum(1 for j in p if j['outcome']=='accepted'),avg_delta=a['delta'],frames=a['n'],max_error=a['error'],events=len(a['events']),
           within100=sum(e['plan'] is not None and e['plan']<100 for e in a['events']) if p else None,sha256=a['sha'])
        rows.append(row);scores.append(row)
    out=dict(Counter(x['status'] for x in scores))
    stats=metrics[mode]=dict(outcome=out,frames=sum(x['frames'] for x in scores),minrtf=min(x['rtf'] for x in scores),accepted=sum(x['accepted'] for x in scores))
    gain=sum(a['status']=='finish' and b['status']!='finish' for a,b in zip(rows,scores))
    loss=sum(a['status']!='finish' and b['status']=='finish' for a,b in zip(rows,scores))
    both=[(a,b) for a,b in zip(rows,scores) if a['status']==b['status']=='finish']
    prob=min(1.,2*sum(math.comb(gain+loss,k) for k in range(min(gain,loss)+1))/2**(gain+loss))
    stats.update(gain=gain,loss=loss,p=prob,paired=len(both),speed=[16*len(both)/sum(x[i]['time'] for x in both) for i in (0,1)] if both else [])
    print(mode,stats,flush=True)
with (root/'results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(root/'summary.json').write_text(json.dumps(metrics,indent=2))
