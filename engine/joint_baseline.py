"""Re-run the unmodified V1 controller on each matched course."""
from pathlib import Path
from trial import Track, cases, Forecast, trial, torch
import sys

def bench_cases():
    yield from cases()
    for t in cases():
        if t.name in ('slope','push'):
            yield Track(t.name,t.value,t.seed+400)

if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path(sys.argv[1])
    wm=None
    for t in bench_cases():
        if len(sys.argv)>2 and t.name not in sys.argv[2]:continue
        if (root/f'{t.name}-{t.seed}-adaptive'/'result.json').exists():continue
        b=t.build()
        if wm is None:wm=Forecast(b)
        trial(t,b,wm,'adaptive',root)
