"""Tiny file-lock job queue for the argyrodite MD runs. Start any number of workers; each claims
the next unclaimed job atomically (O_EXCL marker file), runs it, and moves on.
Order: all six configurations at 800 K, then 650 K, then 500 K.
Usage: python -m src.six_material_queue worker <worker_name>
       python -m src.six_material_queue status
"""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MD=ROOT/'data/processed/six_material_study/md'
CLAIMS=MD/'claims'
CONFIGS=[('Li6PS5Cl','experimental'),('Li6PS5Cl','ordered'),('Li6PS5Br','experimental'),('Li6PS5Br','ordered'),
         ('Li6PS5I','ordered'),('Li6PS5I','disordered_counterfactual')]
JOBS=[(m,c,T) for T in (800,650,500) for m,c in CONFIGS]


def name(job):return f'{job[0]}_{job[1]}_{job[2]}K'


def worker(wname):
    CLAIMS.mkdir(parents=True,exist_ok=True)
    py=str(ROOT/'experiments/mlip_venv/bin/python')
    for job in JOBS:
        marker=CLAIMS/(name(job)+'.claim')
        try:fd=os.open(marker,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:continue
        os.write(fd,json.dumps({'worker':wname,'start':time.strftime('%Y-%m-%d %H:%M:%S')}).encode());os.close(fd)
        logf=open(MD/'logs'/(name(job)+'.log'),'w') if (MD/'logs').mkdir(exist_ok=True) is None else None
        rc=subprocess.call([py,'-W','ignore','-m','src.six_material_md','run',job[0],job[1],str(job[2])],cwd=ROOT,stdout=logf,stderr=subprocess.STDOUT)
        logf.close()
        (CLAIMS/(name(job)+'.exit')).write_text(str(rc))
    print(wname,'no jobs left')


def status():
    from src.md_resume import workers_alive
    alive=workers_alive('src.six_material_queue')
    for job in JOBS:
        run=MD/'runs'/name(job);s='queued'
        c=CLAIMS/(name(job)+'.claim')
        if c.exists():s='skipped (design)' if 'skipped_by_design' in c.read_text() else 'running'
        if (run/'progress.json').exists():
            p=json.loads((run/'progress.json').read_text());s=f"running {p['production_steps_done']}/{p['of']} ({p['elapsed_h']:.1f} h)"
        if s.startswith('running') and not alive:s+='  [STALLED: no live worker -> requeue + relaunch]'
        if (run/'done.json').exists():s='done %.1f h'%json.loads((run/'done.json').read_text())['wall_hours']
        e=CLAIMS/(name(job)+'.exit')
        if e.exists() and e.read_text().strip()!='0':s='FAILED exit '+e.read_text().strip()
        print(f'{name(job):45s} {s}')


if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2])
    elif sys.argv[1]=='requeue':
        from src.md_resume import requeue
        requeue(CLAIMS,[(name(j),MD/'runs'/name(j)) for j in JOBS],'src.six_material_queue')
    else:status()
