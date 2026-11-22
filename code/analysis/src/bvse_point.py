"""Point-wise BVSE energy (round 52), identical in form to BVlain 0.25.1 `bvse_distribution` with its defaults
(r_cut 10 Å, k = 100 nearest framework atoms, f = 0.74, ASE covalent radii). numpy/scipy only.
Parameters are read from experiments/bvsepath52/bv_params.json, exported from BVlain's own data files."""
import json
from pathlib import Path

import numpy as np
from scipy.special import erfc

PAR = json.loads((Path(__file__).resolve().parents[1]/'experiments/bvsepath52/bv_params.json').read_text())
Q_MOB = {'Li': 1, 'Na': 1, 'K': 1, 'Mg': 2}


def atom_params(ion, el, q):
    """Per-atom arrays for framework atoms (element symbols el, formal charges q). Returns None if an anion lacks a pair parameter."""
    M = PAR['morse'][ion]; n = len(el)
    rmin, alpha, d0 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, (e, c) in enumerate(zip(el, q)):
        if c < 0:
            p = M.get(f'{e}{int(round(c))}')
            if p is None or abs(c - round(c)) > 1e-6: return None
            rmin[i], alpha[i], d0[i] = p['r_min'], p['alpha'], p['d0']
    rc = np.array([PAR['rc'][e] for e in el]); nq = np.array([PAR['n'][e] for e in el], float)
    return dict(rmin=rmin, alpha=alpha, d0=d0, rc=rc, n=nq, q=np.asarray(q, float))


def energy(pts, cart, ap, ion, chunk=64):
    """E_BV at each point (eV). cart: framework positions with periodic images; ap: atom_params of the same atoms."""
    qm = Q_MOB[ion]; rcm = PAR['rc'][ion]; nm = PAR['n'][ion]; f = PAR['f']; rcut = PAR['r_cut']; k = PAR['k']
    qc = np.where(ap['q']*qm > 0, ap['q'], 0.0)
    out = np.empty(len(pts))
    for s in range(0, len(pts), chunk):
        D = np.linalg.norm(pts[s:s + chunk, None] - cart[None], axis=-1)
        if D.shape[1] > k:
            idx = np.argpartition(D, k - 1, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(D.shape[1]), (len(D), 1))
        r = np.take_along_axis(D, idx, 1); ok = r <= rcut; r = np.where(ok, r, np.inf)
        g = lambda a: a[idx]
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            mo = g(ap['d0'])*((np.exp(g(ap['alpha'])*(g(ap['rmin']) - r)) - 1)**2 - 1)/2
            co = 14.4*(qm*g(qc)/np.sqrt(nm*g(ap['n'])))*(1/r)*erfc(r/(f*(rcm + g(ap['rc']))))
        out[s:s + chunk] = np.nan_to_num(np.where(ok, mo, 0.0), nan=0.0).sum(1) + np.nan_to_num(np.where(ok, co, 0.0), nan=0.0).sum(1)
    return out
