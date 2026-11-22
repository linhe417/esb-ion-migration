"""Round 14b step 2: dd_fast (authors' NEB-free Δd) with pair bookkeeping on the pristine supercells.
Run (project root): experiments/dd_venv/bin/python -I -W ignore src/dd_free_run.py [workers]
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_fast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/dd_free14'


def job(a):
    ic, ion = a
    out = OUT/'json'/f'{ic}.json'
    if out.exists(): return
    t0 = time.time()
    try:
        r = dd_fast.run(str(OUT/'pristine_cif'/f'{ic}.cif'), ion); r['ion'] = ion
    except Exception as e:
        r = {'status': 'error', 'error': repr(e), 'ion': ion}
    r['seconds'] = time.time() - t0
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(r)); tmp.replace(out)


if __name__ == '__main__':
    (OUT/'json').mkdir(parents=True, exist_ok=True)
    jobs = sorted(json.loads((OUT/'jobs.json').read_text()).items())
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, maxtasksperchild=10) as p:
        for _ in p.imap_unordered(job, jobs): pass
