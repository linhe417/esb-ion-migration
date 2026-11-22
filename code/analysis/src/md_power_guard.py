"""Power guard for the six-material MD queues (added 2026-11-08 after the second battery run-down:
charger unplugged 11-07 15:14, Mac died ~17:56 under three MD workers, queues then sat idle ~21 h).

The checkpoints already cap a crash at one checkpoint interval; what cost time was nobody relaunching.
Every CHECK_S seconds:
  * AC power for two checks in a row -> per queue with no live worker: requeue stale claims, then launch
    the missing workers (w1, w2 argyrodite; g1 garnet). Once the garnet queue has nothing left to claim,
    argyrodite worker w3 takes its slot. A queue holding a genuinely failed job (non-zero .exit) is left
    alone and logged, so a crashing job is never relaunched in a loop.
  * battery at <= STOP_PCT -> SIGTERM the workers first (so they cannot record an exit code and move on),
    then their MD children. Resume loses at most one checkpoint (1000 steps: ~32 min argyrodite, ~12 min garnet).
  * battery above STOP_PCT -> no change, no launches.
Exits once both queues are finished. Log: data/processed/six_material_study/power_guard.log

Usage (system python3, from the project root):
    nohup python3 -m src.md_power_guard >/dev/null 2>&1 &
    python3 -m src.md_power_guard once      # one check, then exit (testing)
"""
import os,re,signal,subprocess,sys,time
from pathlib import Path
from src import six_material_queue as AQ, six_material_garnet as GQ

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'data/processed/six_material_study'
LOG=STUDY/'power_guard.log'
STOP_PCT=40
CHECK_S=60


def log(msg):
    with open(LOG,'a') as f:f.write(time.strftime('%Y-%m-%d %H:%M:%S ')+msg+'\n')


def power():
    out=subprocess.run(['pmset','-g','batt'],capture_output=True,text=True).stdout
    m=re.search(r'(\d+)%',out)
    return "'AC Power'" in out,int(m.group(1)) if m else -1


def pids(pattern):
    r=subprocess.run(['pgrep','-f',pattern],capture_output=True,text=True)
    return [int(x) for x in r.stdout.split() if int(x)!=os.getpid()]


QUEUES={  # module -> (claims dir, [(stem, run dir)], child pattern, worker names in launch order)
    'src.six_material_queue':(AQ.CLAIMS,[(AQ.name(j),AQ.MD/'runs'/AQ.name(j)) for j in AQ.JOBS],'src.six_material_md run',AQ.MD/'logs'),
    'src.six_material_garnet':(GQ.OUT/'claims',[(f'{g}_{T}K',GQ.OUT/'runs'/f'{g}_{T}K') for g,T in GQ.JOBS],'src.six_material_garnet run',GQ.OUT/'logs'),
}


def job_state(claims,stem,run):
    c=claims/(stem+'.claim');e=claims/(stem+'.exit')
    if (run/'done.json').exists():return 'done'
    if c.exists() and 'skipped_by_design' in c.read_text():return 'skipped'
    if e.exists() and e.read_text().strip()!='0':return 'failed'
    return 'claimed' if c.exists() else 'unclaimed'


def states(mod):
    claims,jobs,_,_=QUEUES[mod]
    return [job_state(claims,s,r) for s,r in jobs]


def alive_workers(mod):
    return {w for w in ('w1','w2','w3','g1') if pids(f'{mod} worker {w}')}


def launch(mod,w):
    logdir=QUEUES[mod][3];logdir.mkdir(exist_ok=True)
    with open(logdir/f'worker_{w}.out','a') as f:
        subprocess.Popen(['caffeinate','-ims','python3','-m',mod,'worker',w],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL,start_new_session=True)
    log(f'launched {mod} worker {w}')


def stop_all(pct):
    ws=pids('src.six_material_queue worker')+pids('src.six_material_garnet worker')
    if not ws:return
    for p in ws:os.kill(p,signal.SIGTERM)
    time.sleep(3)
    kids=[p for mod in QUEUES for p in pids(QUEUES[mod][2])]
    for p in kids:os.kill(p,signal.SIGTERM)
    log(f'battery {pct}% <= {STOP_PCT}%: stopped {len(ws)} worker proc(s) and {len(kids)} MD proc(s)')


WARNED=set()


def ensure_running():
    plan={'src.six_material_queue':['w1','w2'],'src.six_material_garnet':['g1']}
    for mod in QUEUES:
        st=states(mod)
        if 'failed' in st:
            if mod not in WARNED:log(f'{mod}: a job has a non-zero exit code; not requeueing/launching this queue (needs a look)')
            WARNED.add(mod);continue
        if not alive_workers(mod) and 'claimed' in st:
            r=subprocess.run(['python3','-m',mod,'requeue'],cwd=ROOT,capture_output=True,text=True)
            log(f'{mod} requeue: '+(r.stdout+r.stderr).strip().replace('\n','; '))
    if 'unclaimed' not in states('src.six_material_garnet') and not alive_workers('src.six_material_garnet'):
        plan['src.six_material_queue'].append('w3')
    for mod,ws in plan.items():
        if 'failed' in states(mod) or 'unclaimed' not in states(mod):continue
        for w in sorted(set(ws)-alive_workers(mod)):
            if 'unclaimed' in states(mod):launch(mod,w);time.sleep(5)  # let it claim before the next one looks


def finished():
    return all(s in ('done','skipped') for mod in QUEUES for s in states(mod))


def check(prev_ac):
    ac,pct=power()
    if ac and prev_ac:ensure_running()
    elif not ac and pct<=STOP_PCT:stop_all(pct)
    return ac


if __name__=='__main__':
    if sys.argv[1:]==['once']:
        ac,pct=power();print('AC' if ac else 'battery',f'{pct}%',{m:states(m) for m in QUEUES},{m:alive_workers(m) for m in QUEUES})
        sys.exit()
    log(f'guard started pid {os.getpid()} (stop at <= {STOP_PCT}% on battery)')
    prev=False
    while not finished():
        try:prev=check(prev)
        except Exception as e:log(f'error: {e!r}')
        time.sleep(CHECK_S)
    log('all jobs done or skipped; guard exiting')
