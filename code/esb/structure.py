"""ESB for a crystal structure: every hop up to 7 A and the structure-level percolation barrier (Algorithm 1, steps 1-8).

Same computation as src/s4_struct_run.py:c2_structure of the analysis code (used for every structure-level result in
the paper), extended to return the per-hop values.
"""
import math

import numpy as np
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .core import c2_path, percolation_threshold
from .cutoffs import cutoffs
from .oxidation import ANIONS, Q_ION, oxidation_dict

MAXHOP = 7.0


def _cloud(s, el, q, cat, reach):
    M = s.lattice.matrix; F = s.frac_coords
    sp = [abs(np.linalg.det(M))/np.linalg.norm(np.cross(M[(a+1) % 3], M[(a+2) % 3])) for a in range(3)]
    n = [int(math.ceil(reach/x)) + 1 for x in sp]
    shifts = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    cloud = ((F[None] + shifts[:, None]).reshape(-1, 3)) @ M
    return (cloud, np.tile(np.arange(len(s)), len(shifts)), np.repeat(shifts, len(s), axis=0),
            np.tile(el, len(shifts)), np.tile(q, len(shifts)), np.tile(cat, len(shifts)))


def esb_structure(s, ion='Li', max_hop=MAXHOP, symprec=0.01):
    """s: ordered pymatgen Structure with integer occupancies. Returns (hops, summary).

    hops: list of dicts (site_i, site_j, image, hop_length, esb, esb_electrostatic_only, equivalent_to);
    summary: dict with esb_3d (smallest barrier at which the hops percolate in 3D; nan if never within max_hop),
    the electrostatic-only and hop-length analogues, and counts.
    """
    if not s.is_ordered:
        raise ValueError('ESB v1.0 needs an ordered structure with integer occupancies')
    cut = cutoffs(ion)
    ox = oxidation_dict(s.composition)
    el = np.array([site.specie.symbol for site in s]); q = np.array([ox.get(e, 0.0) for e in el])
    cat = np.array([e not in ANIONS for e in el]); M = s.lattice.matrix; F = s.frac_coords
    mob = [i for i, e in enumerate(el) if e == ion]; idx = {i: n for n, i in enumerate(mob)}
    if len(mob) < 1:
        raise ValueError(f'no {ion} in structure')
    try: orb = list(SpacegroupAnalyzer(s, symprec=symprec).get_symmetry_dataset().equivalent_atoms)
    except Exception: orb = list(range(len(s)))
    pairs = {}
    for i in mob:
        for nb in s.get_neighbors(s[i], max_hop):
            j = nb.index
            if el[j] != ion: continue
            img = tuple(int(round(x)) for x in nb.image)
            if (j, img) == (i, (0, 0, 0)): continue
            key = (i, j, img) if (i, j) < (j, i) or (i == j and img > tuple(-x for x in img)) else (j, i, tuple(-x for x in img))
            pairs[key] = float(nb.nn_distance)
    cloud, atom_of, shift_of, elc, qc, catc = _cloud(s, el, q, cat, max_hop/2 + 1.5 + 6.5 + 1.0)
    groups, vals, rep = {}, {}, {}
    for (i, j, img), d in pairs.items():
        x0 = F[i] @ M; x1 = (F[j] + np.array(img)) @ M; mid = 0.5*(x0 + x1)
        dm = np.sort(np.linalg.norm(cloud - mid, axis=1))
        fp = (tuple(sorted((orb[i], orb[j]))), round(d, 3), tuple(np.round(dm[2:8], 2)))
        if fp in groups:
            vals[(i, j, img)] = vals[groups[fp]]; rep[(i, j, img)] = groups[fp]; continue
        drop = ((atom_of == i) & np.all(shift_of == 0, axis=1)) | ((atom_of == j) & np.all(shift_of == np.array(img), axis=1))
        c2, ec, L = c2_path(cloud[~drop], elc[~drop], qc[~drop], catc[~drop], x0, x1, Q_ION[ion], cut, return_ec=True)
        vals[(i, j, img)] = (c2, ec, L); groups[fp] = (i, j, img); rep[(i, j, img)] = (i, j, img)
    keys = list(vals)
    edges = [(idx[i], idx[j], img) for (i, j, img) in keys]
    V = np.array([vals[k] for k in keys]) if keys else np.zeros((0, 3))
    hops = [{'site_i': i, 'site_j': j, 'image': list(img), 'hop_length': vals[(i, j, img)][2], 'esb': vals[(i, j, img)][0],
             'esb_electrostatic_only': vals[(i, j, img)][1], 'equivalent_to': list(rep[(i, j, img)][:2]) + [list(rep[(i, j, img)][2])]}
            for (i, j, img) in keys]
    summary = {'ion': ion, 'formula': s.composition.reduced_formula, 'n_mobile': len(mob), 'n_hops': len(pairs), 'n_unique_hops': len(groups),
               'oxidation_states': ox}
    for c, nm in enumerate(['esb_3d', 'esb_electrostatic_only_3d', 'hop_length_3d']):
        summary[nm] = percolation_threshold(len(mob), edges, V[:, c]) if len(V) else float('nan')
    return hops, summary
