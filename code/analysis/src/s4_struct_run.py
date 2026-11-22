"""Round 17a: C2_3D / hop_3D on the 113 S4-overlap structures (pristine supercells from 14b), any mobile ion.
Run (project root): experiments/dd_venv/bin/python -I -W ignore src/s4_struct_run.py [workers]
"""
import json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import dd_fast
from c2_fast import c2_path, percolation_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/paper_checks17'
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
Q_ION = {'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Mg': 2.0}
MAXHOP = 7.0


def c2_structure(s, ion, cut):
    ox = dd_fast._oxidation_dict_fast(s.composition)
    el = np.array([site.specie.symbol for site in s]); q = np.array([ox.get(e, 0.0) for e in el])
    cat = np.array([e not in ANIONS for e in el]); M = s.lattice.matrix; F = s.frac_coords
    mob = [i for i, e in enumerate(el) if e == ion]; idx = {i: n for n, i in enumerate(mob)}
    try: orb = list(SpacegroupAnalyzer(s, symprec=0.01).get_symmetry_dataset().equivalent_atoms)
    except Exception: orb = list(range(len(s)))
    pairs = {}
    for i in mob:
        for nb in s.get_neighbors(s[i], MAXHOP):
            j = nb.index
            if el[j] != ion: continue
            img = tuple(int(round(x)) for x in nb.image)
            if (j, img) == (i, (0, 0, 0)): continue
            key = (i, j, img) if (i, j) < (j, i) or (i == j and img > tuple(-x for x in img)) else (j, i, tuple(-x for x in img))
            pairs[key] = float(nb.nn_distance)
    sp = [abs(np.linalg.det(M))/np.linalg.norm(np.cross(M[(a+1) % 3], M[(a+2) % 3])) for a in range(3)]
    reach = MAXHOP/2 + 1.5 + 6.5 + 1.0; n = [int(math.ceil(reach/x)) + 1 for x in sp]
    shifts = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    cloud = ((F[None] + shifts[:, None]).reshape(-1, 3)) @ M
    atom_of = np.tile(np.arange(len(s)), len(shifts)); shift_of = np.repeat(shifts, len(s), axis=0)
    elc, qc, catc = np.tile(el, len(shifts)), np.tile(q, len(shifts)), np.tile(cat, len(shifts))
    groups, vals = {}, {}
    for (i, j, img), d in pairs.items():
        x0 = F[i] @ M; x1 = (F[j] + np.array(img)) @ M; mid = 0.5*(x0 + x1)
        dm = np.sort(np.linalg.norm(cloud - mid, axis=1))
        fp = (tuple(sorted((orb[i], orb[j]))), round(d, 3), tuple(np.round(dm[2:8], 2)))
        if fp in groups: vals[(i, j, img)] = vals[groups[fp]]; continue
        drop = ((atom_of == i) & np.all(shift_of == 0, axis=1)) | ((atom_of == j) & np.all(shift_of == np.array(img), axis=1))
        c2, ec, L = c2_path(cloud[~drop], elc[~drop], qc[~drop], catc[~drop], x0, x1, Q_ION[ion], cut, return_ec=True)
        vals[(i, j, img)] = (c2, ec, L); groups[fp] = (i, j, img)
    edges = [(idx[i], idx[j], img) for (i, j, img) in vals]; V = np.array([vals[k] for k in vals]) if vals else np.zeros((0, 3))
    res = {'n_mobile': len(mob), 'n_pairs': len(pairs), 'n_unique': len(groups)}
    for c, nm in enumerate(['C2_3D', 'Ec_3D', 'hop_3D']):
        res[nm] = percolation_threshold(len(mob), edges, V[:, c]) if len(V) else np.nan
    return res


def job(a):
    ic, ion = a
    out = OUT/'struct'/f'{ic}.json'
    if out.exists(): return
    t0 = time.time(); rec = {'icsd': ic, 'ion': ion}
    try:
        cut = pd.read_csv(ROOT/f'experiments/uma_neb/si_csv/S5_{ion}.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
        rec.update(c2_structure(Structure.from_file(str(ROOT/'experiments/dd_free14/pristine_cif'/f'{ic}.cif')), ion, cut))
    except Exception as e: rec['error'] = repr(e)
    rec['seconds'] = time.time() - t0
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


if __name__ == '__main__':
    (OUT/'struct').mkdir(parents=True, exist_ok=True)
    jobs = json.loads((OUT/'s4_jobs.json').read_text())
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, maxtasksperchild=4) as p:
        for _ in p.imap_unordered(job, sorted(jobs.items())): pass
