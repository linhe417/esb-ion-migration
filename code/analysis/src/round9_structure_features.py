"""Round 9 structure features for the 219-record USMNet cohort (run with experiments/sim_venv/bin/python).

occ  : occupancy-weighted Li-centred radial structure functions. Li sites are recovered by symmetry exactly as in
       src/physical_integer_repair.candidate_sites; each site gets weight = (Li in its orbit) / (sites in its orbit),
       so no single integer configuration has to be chosen. Li-Li pairs closer than 1.5 A (cannot be co-occupied)
       are dropped. Same grid and smearing as round 6 (0.5-10 A, 0.2 A step, sigma 0.2 A). Framework partial
       occupancy (e.g. S/Cl, Zr/Ta) is not represented.
chgnet: pretrained CHGNet 0.3.0 embeddings (crystal feature + mean Li atom feature), no training or fine-tuning.
       Repaired/unchanged records use the three physical_integer_v1 configurations (averaged); not-repairable
       records use the original USMNet cell (flagged).
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/vendor'))
from ase.io import read
from ase.neighborlist import neighbor_list
from src.physical_integer_repair import candidate_sites, read_ordered, SYMPRECS, DMIN

CIFS = ROOT/'data/raw/usmnet_2026/origin_cifs'
PHYS = ROOT/'data/processed/physical_integer_v1'
COHORT = ROOT/'experiments/paper_factors_round6/cohort_features.csv'
OUT = ROOT/'experiments/round9_checks'
GRID = np.arange(.5, 10.-1e-9, .2); SIGMA = .2; RMAX = 10.
SEEDS = (17, 42, 2026)


def smear(x, w=None):
    w = np.ones(len(x)) if w is None else w
    return (np.exp(-(GRID[:, None]-x[None, :])**2/(2*SIGMA**2))*w[None, :]).sum(1)


def occupancy_features(name, manifest):
    a = read_ordered(CIFS/f'{name}.cif')
    rec = manifest[name]
    order = ([rec['symprec']] if rec.get('symprec') else [])+[s for s in SYMPRECS if s != rec.get('symprec')]
    c = None
    for sp in order:
        c = candidate_sites(a, sp)
        if c is not None: break
    fw = np.flatnonzero(a.numbers != 3)
    if c is None:   # no symmetry: fall back to the CIF Li positions, weight 1
        pos = a.positions[a.numbers == 3]; w = np.ones(len(pos)); orbit = np.arange(len(pos)); used = None
    else:
        pos = c['pos']; orbit = c['orbit']; used = sp
        n_li = np.bincount(orbit[c['li_site']], minlength=orbit.max()+1).astype(float)
        n_site = np.bincount(orbit, minlength=orbit.max()+1).astype(float)
        occ = np.divide(n_li, n_site, out=np.zeros_like(n_li), where=n_site > 0).clip(0, 1)
        w = occ[orbit]
    from ase import Atoms
    b = Atoms(list(np.array(a.get_chemical_symbols())[fw])+['Li']*len(pos),
              positions=np.vstack([a.positions[fw], pos]), cell=a.cell, pbc=True)
    nf = len(fw); wt = np.concatenate([np.ones(nf), w])
    i, j, d = neighbor_list('ijd', b, RMAX)
    fps = []; lix = []
    for s in range(len(pos)):
        k = nf+s; m = i == k
        nonli = m & (j < nf); lili = m & (j >= nf) & (d >= DMIN)
        dn = d[nonli]
        shell = dn <= 1.25*dn.min()
        lix.append(dn[shell].mean())
        fps.append(np.concatenate([smear(dn), smear(d[lili], wt[j[lili]])]))
    fps = np.array(fps); ws = w/w.sum()
    out = {'name': name, 'occ_symprec': used, 'occ_n_sites': len(pos), 'occ_n_Li': int((a.numbers == 3).sum()),
           'occ_sites_per_Li': len(pos)/max(1, (a.numbers == 3).sum()),
           'occ_partial_site_fraction': float((w < .999).mean()), 'occ_mean_site_occupancy': float(w.mean()),
           'occ_n_orbits': int(len(set(orbit))), 'occ_Li_X_shell_mean_A': float((np.array(lix)*ws).sum())}
    out.update({f'occ_rsf_nonLi_{k}': v for k, v in enumerate((fps[:, :len(GRID)]*ws[:, None]).sum(0))})
    out.update({f'occ_rsf_Li_{k}': v for k, v in enumerate((fps[:, len(GRID):]*ws[:, None]).sum(0))})
    return out


def chgnet_features(names, manifest):
    import torch
    torch.set_num_threads(4)
    from pymatgen.core import Structure
    from chgnet.model import CHGNet
    model = CHGNet.load(use_device='cpu', verbose=False)
    rows = []
    for k, name in enumerate(names):
        st = manifest[name]['status']
        if st in ('unchanged', 'repaired'):
            atoms = [read(PHYS/'structures'/f'{name}_s{s}.extxyz') for s in SEEDS]
            if st == 'unchanged': atoms = atoms[:1]
            src = st
        else:
            atoms = [read_ordered(CIFS/f'{name}.cif')]; src = 'original_cell_not_repairable'
        crys, li = [], []
        for a in atoms:
            s = Structure(a.cell.array, a.get_chemical_symbols(), a.positions, coords_are_cartesian=True)
            p = model.predict_structure(s, task='e', return_crystal_feas=True, return_atom_feas=True)
            crys.append(np.asarray(p['crystal_fea'], float)); af = np.asarray(p['atom_fea'], float)
            li.append(af[a.numbers == 3].mean(0))
        c, l = np.mean(crys, 0), np.mean(li, 0)
        rows.append({'name': name, 'chgnet_source': src, **{f'chgnet_crys_{i}': v for i, v in enumerate(c)},
                     **{f'chgnet_li_{i}': v for i, v in enumerate(l)}})
        if k % 25 == 0: print('chgnet', k, '/', len(names), flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = pd.read_csv(COHORT, usecols=['name']).name.astype(str).tolist()
    manifest = {r['name']: r for r in json.loads((PHYS/'manifest.json').read_text())['records']}
    what = sys.argv[1:] or ['occ', 'chgnet']
    if 'occ' in what:
        t = time.monotonic(); rows = []
        for k, n in enumerate(names):
            rows.append(occupancy_features(n, manifest))
            if k % 25 == 0: print('occ', k, '/', len(names), flush=True)
        pd.DataFrame(rows).to_csv(OUT/'occ_features.csv', index=False); print('occ done', round(time.monotonic()-t), 's')
    if 'chgnet' in what:
        t = time.monotonic()
        chgnet_features(names, manifest).to_csv(OUT/'chgnet_features.csv', index=False)
        print('chgnet done', round(time.monotonic()-t), 's')


if __name__ == '__main__':
    main()
