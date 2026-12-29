"""Fresh matched trials on a single GPU. No selection on previous test outcomes."""
from pathlib import Path
import sys,hashlib,os,subprocess,json,secrets,random,datetime
from expedition import sample
root=Path(__file__).resolve().parent
arms=['full','stock','physics','no_ppo','no_mpc','bank']
arms.reverse()
d=Path(sys.argv[1]).resolve()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run():
    if not d.exists():
        d.mkdir(parents=True)
        files=[p for p in root.rglob('*') if p.is_file()
               and not any(k in ('.venv','.cache','__pycache__','runs','training') or k.startswith('demo-') for k in p.relative_to(root).parts)
               and p.suffix not in ['.pyc','.log']]
        (d/'freeze.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(root))+'\n' for p in sorted(files)))
        import time
        lock=dict(utc=now(),mono_ns=time.monotonic_ns(),hash=digest(d/'freeze.sha256'),arms=arms,n=60,version=15)
        (d/'freeze.json').write_text(json.dumps(lock))
        g=random.Random(secrets.randbits(256));cases=[sample(g,15,i) for i in range(60)]
        g.shuffle(cases)
        for i,c in enumerate(cases):c['id']=str(160041+i)
        (d/'cases.json').write_text(json.dumps(cases))
        (d/'draw.json').write_text(json.dumps(dict(utc=now(),mono_ns=time.monotonic_ns(),hash=digest(d/'cases.json'),lock=lock['hash'])))
    lock=json.loads((d/'freeze.json').read_text());draw=json.loads((d/'draw.json').read_text())
    assert lock['hash']==draw['lock']==digest(d/'freeze.sha256') and draw['hash']==digest(d/'cases.json') and draw['mono_ns']>lock['mono_ns']
    for a in arms:
        subprocess.run(['sha256sum','-c','--quiet',str(d/'freeze.sha256')],cwd=root,check=True)
        folder=d/a;folder.mkdir(exist_ok=True)
        (folder/'cases.json').write_bytes((d/'cases.json').read_bytes())
        if len(list(folder.glob('*/result.json')))==lock['n']:continue
        print(now(),a,flush=True)
        with (d/(a+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-Bu',str(root/'compare15.py'),str(folder),a],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert len(list(folder.glob('*/result.json')))==lock['n']
    (d/'done').write_text(now())
if __name__=='__main__':run()
