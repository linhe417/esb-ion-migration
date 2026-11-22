"""Feasibility pilot for the structural-robustness (STR) idea: how does the percolation Δd of the round-10
integer structures respond to random Gaussian displacements? Pilot only: no hypothesis test, no labels used.

Run (from the project root): experiments/dd_venv/bin/python -I src/str_pilot.py [workers]
Each structure: one unperturbed run plus 3 replicates at RMS displacement 0.05, 0.10, 0.20 Å
(all atoms, isotropic, applied to the CIF cell before dd_fast builds its supercell).
"""
import json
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
CIF = ROOT/'experiments/dd_round10/cif'
OUT = ROOT/'experiments/str_pilot'
AMPS = (0.05, 0.10, 0.20)
REPS = 3


def make_cif(name, amp, rep):
    s = CifParser(str(CIF/f'{name}_s17.cif')).get_structures(primitive=False)[0]
    if amp > 0:
        rng = np.random.default_rng(zlib.crc32(f'{name}|{amp}|{rep}'.encode()))
        disp = rng.normal(0.0, amp/np.sqrt(3), size=(len(s), 3))
        for i, v in enumerate(disp):
            s.translate_sites([i], v, frac_coords=False, to_unit_cell=True)
    p = OUT/'cif'/f'{name}_a{amp:.2f}_r{rep}.cif'
    CifWriter(s).write_file(str(p))
    return p


def job(args):
    name, amp, rep = args
    out = OUT/'json'/f'{name}_a{amp:.2f}_r{rep}.json'
    if out.exists():
        return
    t0 = time.time()
    try:
        r = dd_fast.run(str(make_cif(name, amp, rep)), 'Li')
        rec = {'name': name, 'amp': amp, 'rep': rep, 'status': r['status'], 'dim_path': r.get('dim_path'),
               'n_unique_paths': r.get('n_unique_paths'), 'path_dd': r.get('path_dd'), 'seconds': time.time()-t0}
    except Exception as e:
        rec = {'name': name, 'amp': amp, 'rep': rep, 'status': 'error', 'error': repr(e), 'seconds': time.time()-t0}
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec)); tmp.replace(out)


def main():
    (OUT/'cif').mkdir(parents=True, exist_ok=True); (OUT/'json').mkdir(parents=True, exist_ok=True)
    names = json.loads((OUT/'pilot_names.json').read_text())
    jobs = [(n, 0.0, 0) for n in names] + [(n, a, r) for n in names for a in AMPS for r in range(REPS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, maxtasksperchild=5) as pool:
        for _ in pool.imap_unordered(job, jobs):
            pass


if __name__ == '__main__':
    main()
