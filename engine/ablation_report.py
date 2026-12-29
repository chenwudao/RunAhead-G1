"""Paired full-system contrast. Cases are grouped in two pre-generated blocks."""
import json,hashlib,csv,math,sys
from pathlib import Path
from collections import Counter
D=Path(sys.argv[1])
arms=['full','stock','physics','no_ppo','no_mpc','bank']
labels=['完整 V15','原始预测层','物理筛选','关闭 PPO','关闭 MPC','仅步序与基础策略']
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
rows=[];pairs=[];keys=set()
for block in ['ablation','confirm']:
    p=D/block
    lock=load(p/'freeze.json');draw=load(p/'draw.json');cases=load(p/'cases.json')
    assert draw['mono_ns']>lock['mono_ns'] and draw['lock']==lock['hash']==sha(p/'freeze.sha256') and draw['hash']==sha(p/'cases.json')
    results=list(csv.DictReader((p/'results.csv').open()))
    assert len(results)==len(cases)*6 and len(set((x['arm'],x['id']) for x in results))==len(results)
    for c in cases:
        k=(c['phase'],c['entry'],c['appearance']);assert k not in keys
        keys.add(k)
        ms={x['arm']:x for x in results if x['id']==c['id']}
        assert set(ms)==set(arms)
        pairs.append(dict(id=c['id'],scene=c['name'],**{k:ms[k]['status'] for k in arms},**{k+'_s':ms[k]['time'] for k in arms}))
    rows+=results
assert len(rows)==600 and len(keys)==100
for row in rows:
    assert float(row['max_error'])<1e-8
    if row['arm'] in ('bank','no_mpc'):assert int(row['accepted'])==0
    if row['arm'] in ('bank','no_ppo'):assert float(row['avg_delta'])==0
def save(name,z):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as stream:
        w=csv.DictWriter(stream,fieldnames=z[0].keys());w.writeheader();w.writerows(z)
scores=[]
for k,label in zip(arms,labels):
    sub=[x for x in rows if x['arm']==k]
    counts=Counter(x['status'] for x in sub)
    gain=sum(x['full']=='finish' and x[k]!='finish' for x in pairs)
    loss=sum(x[k]=='finish' and x['full']!='finish' for x in pairs)
    p=min(1.,2*sum(math.comb(gain+loss,i) for i in range(min(gain,loss)+1))/2**(gain+loss))
    shared=[x for x in pairs if x[k]==x['full']=='finish']
    speed=[len(shared)*16/sum(float(x[m+'_s']) for x in shared) for m in ('full',k)] if shared else [None,None]
    scores.append(dict(mode=k,label=label,finish=counts['finish'],fall=counts['fall'],off=counts['off'],timeout=counts['timeout'],gain=gain,loss=loss,p=p,shared=len(shared),full_mps=speed[0],other_mps=speed[1],rtf_min=min(float(x['rtf']) for x in sub),plans=sum(int(x['accepted']) for x in sub)))
save('paired100.csv',pairs);save('scores.csv',scores);save('runs600.csv',rows)
bad={r['id'] for r in rows if r['clock_pass']=='0'}
matched=[p for p in pairs if p['id'] not in bad]
clocks={'flagged_runs':sum(int(r['clock_pass'])==0 for r in rows),'excluded_courses':len(bad),'remaining':len(matched),
        'max_ms':max(abs(float(r['raw_gap_ms'])) for r in rows),'tick_max':max(float(r['max_tick_gap_ms']) for r in rows),
        'finishes':{k:sum(x[k]=='finish' for x in matched) for k in arms}}
(D/'clock.json').write_text(json.dumps(clocks,indent=2))
print(clocks)
(D/'scores.json').write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding='utf8')
print(sum(int(r['frames']) for r in rows))
for s in scores:print(s['label'],s['finish'],s['fall'],s['off'],s['gain'],s['loss'],s['p'],s['plans'],s['rtf_min'])
