"""STR risk check, step 2: Δd_3D of supercell-level perturbed structures (dd_fast).

Run (project root): experiments/dd_venv/bin/python -I src/str_risk_run.py [workers]
Jobs: 176 round-11 Li structures at a = 0, 0.05, 0.10, 0.20 Å (3 replicates each),
      plus the 10 pilot materials at a = 0 and 0.10 Å with supercell-level perturbation (risk 3).
"""
import json
import math
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pymatgen.io.cif import CifParser, CifWriter

import dd_fast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/str_risk'
REPS = 3


def sc_reps(length):            # dd_fast / dc_core rule
    return 1 if length in dd_fast.CON_RANGE else math.ceil(10/math.ceil(length))


def supercell(s):
    s = s.copy()
    for _ in range(5):
        reps = [sc_reps(x) for x in (s.lattice.a, s.lattice.b, s.lattice.c)]
        if reps == [1, 1, 1]:
            return s
        s.make_supercell(reps)
    raise RuntimeError('supercell rule did not converge')


def make_cif(src, tag, amp, rep):
    s = supercell(CifParser(str(src)).get_structures(primitive=False)[0])
    if amp > 0:
        rng = np.random.default_rng(zlib.crc32(f'{tag}|{amp}|{rep}'.encode()))
        disp = rng.normal(0.0, amp/np.sqrt(3), size=(len(s), 3))
        for i, v in enumerate(disp):
            s.translate_sites([i], v, frac_coords=False, to_unit_cell=True)
    p = OUT/'cif'/f'{tag}_a{amp:.2f}_r{rep}.cif'
    CifWriter(s).write_file(str(p))
    return p, len(s)


def job(args):
    set_name, tag, src, amp, rep = args
    out = OUT/'json'/f'{tag}_a{amp:.2f}_r{rep}.json'
    if out.exists():
        return
    t0 = time.time()
    try:
        cif, n = make_cif(src, tag, amp, rep)
        r = dd_fast.run(str(cif), 'Li')
        rec = {'set': set_name, 'name': tag, 'amp': amp, 'rep': rep, 'status': r['status'], 'atoms': n,
               'dim_path': r.get('dim_path'), 'n_unique_paths': r.get('n_unique_paths'), 'seconds': time.time()-t0}
    except Exception as e:
        rec = {'set': set_name, 'name': tag, 'amp': amp, 'rep': rep, 'status': 'error', 'error': repr(e),
               'seconds': time.time()-t0}
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec)); tmp.replace(out)


def main():
    (OUT/'cif').mkdir(parents=True, exist_ok=True); (OUT/'json').mkdir(parents=True, exist_ok=True)
    neb = json.loads((OUT/'neb_names.json').read_text())
    pilot = json.loads((ROOT/'experiments/str_pilot/pilot_names.json').read_text())
    jobs = []
    for n in neb:
        src = OUT/'pristine_cif'/f'{n}.cif'
        jobs.append(('neb', n, src, 0.0, 0))
        jobs += [('neb', n, src, a, r) for a in (0.05, 0.10, 0.20) for r in range(REPS)]
    for n in pilot:
        src = ROOT/'experiments/dd_round10/cif'/f'{n}_s17.cif'
        jobs.append(('pilot_sc', f'pilotsc_{n}', src, 0.0, 0))
        jobs += [('pilot_sc', f'pilotsc_{n}', src, 0.10, r) for r in range(REPS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, maxtasksperchild=20) as pool:
        for _ in pool.imap_unordered(job, jobs):
            pass


if __name__ == '__main__':
    main()
