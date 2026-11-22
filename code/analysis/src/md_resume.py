"""Checkpoint / resume support for the six-material MD runs (added 2026-11-07 after a power loss
killed the first launch at ~05:14 with no restartable state).

ASE 3.29 Langevin keeps no state between steps beyond positions, momenta and its RNG, so saving those
three (plus dyn.nsteps and the Li frames sampled so far) lets a run continue on the same trajectory.
Writes are atomic (temp file + os.replace), so a crash during a save leaves the previous checkpoint intact.
"""
import json,os,subprocess
from pathlib import Path
import numpy as np

STATE='state.npz'


def save_state(out,atoms,nsteps,rng,frames,stamps,fmax,elapsed_h):
    tmp=Path(out)/(STATE+'.tmp')
    with open(tmp,'wb') as f:
        np.savez_compressed(f,positions=atoms.get_positions(),momenta=atoms.get_momenta(),nsteps=nsteps,
            rng=json.dumps(rng.bit_generator.state),frames=np.array(frames) if frames else np.empty((0,0,3)),
            stamps=np.array(stamps,dtype=int),fmax=fmax,elapsed_h=elapsed_h)
    os.replace(tmp,Path(out)/STATE)


def load_state(out):
    p=Path(out)/STATE
    if not p.exists():return None
    z=np.load(p)
    return {'positions':z['positions'],'momenta':z['momenta'],'nsteps':int(z['nsteps']),'rng':json.loads(str(z['rng'])),
            'frames':list(z['frames']),'stamps':[int(s) for s in z['stamps']],'fmax':float(z['fmax']),'elapsed_h':float(z['elapsed_h'])}


def restore(atoms,rng,st):
    atoms.set_positions(st['positions'],apply_constraint=False)
    atoms.set_momenta(st['momenta'],apply_constraint=False)
    rng.bit_generator.state=st['rng']


def workers_alive(module):
    """True if a worker process of this queue module is running (pgrep on the command line)."""
    r=subprocess.run(['pgrep','-f',f'{module} worker'],capture_output=True,text=True)
    return any(int(x)!=os.getpid() for x in r.stdout.split())


def requeue(claims,unfinished,module):
    """Remove stale claim markers so workers pick the jobs up again (they resume from state.npz if present).
    unfinished: list of (claim_stem, run_dir). Refuses while any worker of this module is alive."""
    if workers_alive(module):raise SystemExit(f'{module}: workers still running; not touching claims')
    n=0
    for stem,run in unfinished:
        c=Path(claims)/(stem+'.claim');e=Path(claims)/(stem+'.exit')
        if not c.exists() or 'skipped_by_design' in c.read_text() or (Path(run)/'done.json').exists():continue
        c.unlink();n+=1
        if e.exists():e.unlink()
        print('requeued',stem,'(resume)' if (Path(run)/STATE).exists() else '(fresh start)')
    print(n,'job(s) requeued')
