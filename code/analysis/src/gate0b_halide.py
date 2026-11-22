"""Halide disorder, gate 0b (pre-registered: experiments/halide35/gate0_protocol.md, "第 0b 关"): experimentally refined
Y M2/M3 disorder in Li3YCl6, Li arrangement re-optimised electrostatically, Li -> vacant-Li-site exchange energies.
  experiments/sim_venv/bin/python -W ignore -m src.gate0b_halide
"""
import json
import warnings

import numpy as np

from .common import ROOT
from . import qeq34 as Q

warnings.filterwarnings('ignore')
OUT = ROOT/'experiments/halide35'
SEED, NCONF, FRACS, SC = 64700, 10, (0.0, 0.25, 0.434, 0.5), (2, 2, 2)
SA_STEPS, T0, T1 = 40000, 2.0, 0.001


def sites():
    """Candidate positions of the 2x2x2 supercell: fixed (Cl, Y1), split-Y columns (M2, M3) and partial Li sites."""
    from pymatgen.core import Structure
    s = Structure.from_file(ROOT/'data/processed/unified/structures/ei3.cif'); s.make_supercell(SC)
    lat = s.lattice.matrix; fixed, fq, m2, m3, li = [], [], [], [], []
    for site in s:
        for sp, o in site.species.items():
            e = sp.symbol
            if o > 0.999: fixed.append(site.coords); fq.append({'Cl': -1.0, 'Y': 3.0, 'Li': 1.0}[e])
            elif e == 'Y': (m2 if o > 0.5 else m3).append(site.coords)
            elif e == 'Li': li.append(site.coords)
    m2, m3, li = map(np.array, (m2, m3, li)); inv = np.linalg.inv(lat)
    # pair each M2 with the M3 of the same (x, y) column
    pair = []                                    # same (x, y) column, nearest M3 in the +c direction (face-sharing, mutually exclusive)
    for p in m2:
        d = (m3 - p) @ inv; d -= np.round(d); dxy = np.linalg.norm((d*np.array([1, 1, 0])) @ lat, axis=1)
        dzp = d[:, 2] % 1.0; cand = np.where((dxy < 0.3) & (dzp > 1e-6))[0]; pair.append(int(cand[np.argmin(dzp[cand])]))
    assert len(set(pair)) == len(m2), 'M2/M3 column pairing failed'
    return lat, np.array(fixed), np.array(fq), m2, m3[pair], li


def anneal(Phi_ll, phi_ext, n_li, rng):
    """Minimise E = q.phi_ext + 1/2 q Phi_ll q over Li occupancies (q = 1 on occupied sites) by swap Monte Carlo."""
    n = len(phi_ext); occ = np.zeros(n, bool); occ[rng.choice(n, n_li, replace=False)] = True
    pot = phi_ext + Phi_ll[:, occ].sum(1)                         # potential at every Li site from external + occupied Li
    for k in range(SA_STEPS):
        T = T0*(T1/T0)**(k/SA_STEPS); i = rng.choice(np.where(occ)[0]); j = rng.choice(np.where(~occ)[0])
        dE = (pot[j] - Phi_ll[j, i]) - (pot[i] - Phi_ll[i, i])     # move Li i -> j
        if dE < 0 or rng.random() < np.exp(-dE/T):
            occ[i], occ[j] = False, True; pot += Phi_ll[:, j] - Phi_ll[:, i]
    return occ, pot


def metrics(occ, pot, Phi_ll, Dll):
    g = []
    for i in np.where(occ)[0]:
        js = np.where(~occ & (Dll[i] <= 3.6))[0]
        if len(js): g.append(((pot[js] - Phi_ll[js, i]) - (pot[i] - Phi_ll[i, i])).min())
    g = np.sort(np.array(g)); return float(g.mean()), float(g[:max(1, len(g)//10)].mean()), len(g)


def main():
    rng = np.random.default_rng(SEED); lat, F, fq, m2, m3, li = sites(); inv = np.linalg.inv(lat)
    P = np.vstack([F, m2, m3, li]); nF, nM, nL = len(F), len(m2), len(li)
    Phi = Q.K*Q.ewald_matrix(lat, P)
    iM2, iM3, iL = np.arange(nF, nF + nM), np.arange(nF + nM, nF + 2*nM), np.arange(nF + 2*nM, nF + 2*nM + nL)
    Phi_ll = Phi[np.ix_(iL, iL)]; d = (li[:, None] - li[None]) @ inv; d -= np.round(d); Dll = np.linalg.norm(d @ lat, axis=-1)
    n_li = int(round(len(li)*(0.87538 + 0.62462)/2))
    print(f'supercell: fixed {nF}, Y columns {nM}, Li sites {nL}, Li {n_li}')
    out = {}
    for f in FRACS:
        rows = []
        for c in range(1 if f == 0 else NCONF):
            on3 = rng.random(nM) < f if f > 0 else np.zeros(nM, bool)
            q = np.zeros(len(P)); q[:nF] = fq; q[iM2[~on3]] = 3.0; q[iM3[on3]] = 3.0
            phi_ext = Phi[np.ix_(iL, np.arange(len(P)))] @ q          # potential at Li sites from Cl and Y
            best = None
            for s in range(3 if f > 0 else 10):                        # anneal restarts; keep the lowest-energy Li arrangement
                occ, pot = anneal(Phi_ll, phi_ext, n_li, rng); E = phi_ext[occ].sum() + 0.5*Phi_ll[np.ix_(occ, occ)].sum()
                if best is None or E < best[0]: best = (E, occ, pot)
            G, L, n = metrics(best[1], best[2], Phi_ll, Dll)
            rows.append({'f_actual': float(on3.mean()), 'E': float(best[0]), 'G': G, 'L': L})
        out[str(f)] = rows
        Gs = np.array([r['G'] for r in rows]); Ls = np.array([r['L'] for r in rows])
        print(f"f={f:5.3f}  G {Gs.mean():+.3f} ± {Gs.std():.3f}   L {Ls.mean():+.3f} ± {Ls.std():.3f}   (n={len(rows)})", flush=True)
    G0 = out['0.0'][0]['G']; Gm = {f: np.mean([r['G'] for r in out[str(f)]]) for f in FRACS}
    c1 = float(np.mean([r['G'] < G0 for r in out['0.434']])) >= 0.8
    c2 = Gm[0.0] > Gm[0.25] > Gm[0.434]
    res = {'per_f': out, 'G mean': {str(k): float(v) for k, v in Gm.items()}, 'cond1 (>=8/10 below ordered at f=0.434)': c1,
           'cond2 (monotone 0 > 0.25 > 0.434)': bool(c2), 'PASS': bool(c1 and c2)}
    (OUT/'gate0b_results.json').write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: v for k, v in res.items() if k != 'per_f'}, indent=1))


if __name__ == '__main__':
    main()
