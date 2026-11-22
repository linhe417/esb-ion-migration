"""Round 16: C2_3D, Ec_3D, hop_3D (fast C2, frozen parameters) and the authors' structural Δd (dd_fast)
on the 122 Kahle starting structures. Pre-registered: experiments/kahle_c2/protocol.md.

Run (project root): experiments/dd_venv/bin/python -I -W ignore src/kahle_c2_run.py [workers]
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import dd_fast
from c2_fast import c2_path, percolation_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/kahle_c2'
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
MAXHOP = 6.0


def orbits(s):
    try:
        return list(SpacegroupAnalyzer(s, symprec=0.01).get_symmetry_dataset().equivalent_atoms)
    except Exception:
        return list(range(len(s)))


def c2_structure(s):
    ox = dd_fast._oxidation_dict_fast(s.composition)
    el = np.array([site.specie.symbol for site in s]); q = np.array([ox.get(e, 0.0) for e in el])
    cat = np.array([e not in ANIONS for e in el]); M = s.lattice.matrix; F = s.frac_coords
    li = [i for i, e in enumerate(el) if e == 'Li']; liidx = {i: n for n, i in enumerate(li)}
    orb = orbits(s)
    pairs = {}
    for i in li:
        for nb in s.get_neighbors(s[i], MAXHOP):
            j = nb.index
            if el[j] != 'Li': continue
            img = tuple(int(round(x)) for x in nb.image)
            if (j, img) == (i, (0, 0, 0)): continue
            key = (i, j, img) if (i, j) < (j, i) or (i == j and img > tuple(-x for x in img)) else (j, i, tuple(-x for x in img))
            pairs[key] = float(nb.nn_distance)
    # periodic image cloud big enough for the longest hop
    spacing = [abs(np.linalg.det(M))/np.linalg.norm(np.cross(M[(a+1) % 3], M[(a+2) % 3])) for a in range(3)]
    reach = MAXHOP/2 + 1.5 + 6.5 + 1.0
    n = [int(math.ceil(reach/sp)) + 1 for sp in spacing]
    shifts = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    cloud_frac = (F[None, :, :] + shifts[:, None, :]).reshape(-1, 3); cloud = cloud_frac @ M
    atom_of = np.tile(np.arange(len(s)), len(shifts)); shift_of = np.repeat(shifts, len(s), axis=0)
    groups, vals = {}, {}
    for (i, j, img), d in pairs.items():
        x0 = F[i] @ M; x1 = (F[j] + np.array(img)) @ M; mid = 0.5*(x0 + x1)
        dist_mid = np.sort(np.linalg.norm(cloud - mid, axis=1))
        fp = (tuple(sorted((orb[i], orb[j]))), round(d, 3), tuple(np.round(dist_mid[2:8], 2)))
        if fp in groups:
            vals[(i, j, img)] = vals[groups[fp]]; continue
        drop = ((atom_of == i) & np.all(shift_of == 0, axis=1)) | ((atom_of == j) & np.all(shift_of == np.array(img), axis=1))
        c2, ec, L = c2_path(cloud[~drop], np.tile(el, len(shifts))[~drop], np.tile(q, len(shifts))[~drop],
                            np.tile(cat, len(shifts))[~drop], x0, x1, 1.0, CUT, return_ec=True)
        vals[(i, j, img)] = (c2, ec, L); groups[fp] = (i, j, img)
    edges = [(liidx[i], liidx[j], img) for (i, j, img) in vals]
    V = np.array([vals[k] for k in vals]) if vals else np.zeros((0, 3))
    res = {'n_Li': len(li), 'n_pairs': len(pairs), 'n_unique': len(groups)}
    for c, name in enumerate(['C2_3D', 'Ec_3D', 'hop_3D']):
        res[name] = percolation_threshold(len(li), edges, V[:, c]) if len(V) else np.nan
    return res


def job(name):
    out = OUT/'desc'/f'{name}.json'
    if out.exists(): return
    rec = {'name': name}; t0 = time.time()
    try:
        s = Structure.from_file(str(OUT/'structures'/f'{name}.cif'))
        rec.update(c2_structure(s)); rec['seconds_c2'] = time.time() - t0
    except Exception as e:
        rec['c2_error'] = repr(e)
    t1 = time.time()
    try:
        r = dd_fast.run(str(OUT/'structures'/f'{name}.cif'), 'Li')
        dp = {int(k): v for k, v in r['dim_path'].items()}
        rec.update(dd_3D=dp.get(3, np.nan), dd_2D=dp.get(2, np.nan), dd_status=r['status'])
    except Exception as e:
        rec['dd_error'] = repr(e)
    rec['seconds_dd'] = time.time() - t1
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


if __name__ == '__main__':
    (OUT/'desc').mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (OUT/'structures').glob('*.cif'))
    if len(sys.argv) > 2 and sys.argv[2] == '--test':
        names = names[:2]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, maxtasksperchild=5) as p:
        for _ in p.imap_unordered(job, names): pass
