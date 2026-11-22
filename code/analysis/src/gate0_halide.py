"""Halide disorder, gate 0 (pre-registered: experiments/halide35/gate0_protocol.md): unrelaxed point-charge
electrostatics of Li hop-out energies to vacant interstitials, ordered vs M/vacancy-disordered.
  experiments/sim_venv/bin/python -W ignore -m src.gate0_halide
"""
import json
import warnings

import numpy as np
from scipy.spatial import Voronoi

from .common import ROOT
from . import qeq34 as Q

warnings.filterwarnings('ignore')
OUT = ROOT/'experiments/halide35'
ANION = {'F': -1, 'Cl': -1, 'Br': -1, 'I': -1}
SEED, NCONF, FRACS, SC = 64600, 20, (0.25, 0.5), (2, 2, 1)


def pbc_dist(lat, A, B):
    inv = np.linalg.inv(lat); d = (A[:, None, :] - B[None, :, :]) @ inv; d -= np.round(d); return np.linalg.norm(d @ lat, axis=-1)


def holes(lat, anion_cart):
    """Octahedral and tetrahedral interstitials of the anion sublattice from Voronoi vertices."""
    inv = np.linalg.inv(lat); sh = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    pts = (anion_cart[None] + (sh @ lat)[:, None]).reshape(-1, 3)
    V = Voronoi(pts).vertices; f = V @ inv; keep = np.all((f >= -1e-6) & (f < 1 - 1e-6), axis=1); V = V[keep]
    merged = []
    for v in V:
        if not merged or pbc_dist(lat, v[None], np.array(merged)).min() > 0.3: merged.append(v)
    H = np.array(merged); D = pbc_dist(lat, H, anion_cart); d1 = D.min(1); n = (D <= d1[:, None] + 0.25).sum(1)
    return H[n == 6], H[n == 4]


def build(struct, rng=None):
    """Return lattice, cation positions/symbols/charges (formal), anion positions, octahedral and tetrahedral holes."""
    from pymatgen.analysis.bond_valence import BVAnalyzer
    s = struct.copy(); s.make_supercell(SC)
    ox = BVAnalyzer().get_valences(s); sym = np.array([x.specie.symbol for x in s]); X = s.cart_coords; lat = s.lattice.matrix
    an = np.array([e in ANION for e in sym]); oct_, tet = holes(lat, X[an])
    return {'lat': lat, 'sym': sym, 'q': np.array(ox, float), 'X': X, 'an': an, 'oct': oct_, 'tet': tet}


def gaps(lat, X, q, sym, vac):
    """Hop-out energy (eV) of each Li to its lowest vacant interstitial within 3.6 A."""
    P = np.vstack([X, vac]); qq = np.concatenate([q, np.zeros(len(vac))])
    Phi = Q.K*Q.ewald_matrix(lat, P); phi = Phi @ qq; n = len(X); li = np.where(sym == 'Li')[0]
    D = pbc_dist(lat, X[li], vac); g = []
    for a, i in enumerate(li):
        near = np.where(D[a] <= 3.6)[0]
        if len(near) == 0: g.append(np.nan); continue
        h = n + near; dE = q[i]*((phi[h] - q[i]*Phi[h, i]) - (phi[i] - q[i]*Phi[i, i])); g.append(dE.min())
    return np.array(g)


def vacant(B, X, sym):
    cat = ~np.array([e in ANION for e in sym])
    occ = lambda H: pbc_dist(B['lat'], H, X[cat]).min(1) > 0.7 if len(H) else np.zeros(0, bool)
    return B['oct'][occ(B['oct'])], B['tet'][occ(B['tet'])]


def run(name, struct, metal):
    rng = np.random.default_rng(SEED); B = build(struct); lat, sym, q, X = B['lat'], B['sym'], B['q'], B['X']
    vo, vt = vacant(B, X, sym); g0 = gaps(lat, X, q, sym, np.vstack([vo, vt])); thr = np.nanpercentile(g0, 25)
    res = {'name': name, 'n_atoms': len(sym), 'n_oct': len(B['oct']), 'n_tet': len(B['tet']), 'n_vac_oct': len(vo), 'n_vac_tet': len(vt),
           'ordered': {'G': float(np.nanmean(g0)), 'P': float(np.mean(g0 < thr)), 'g_min': float(np.nanmin(g0))}, 'disordered': {}}
    M = np.where(sym == metal)[0]
    for f in FRACS:
        Gs, Ps, mins = [], [], []
        for _ in range(NCONF):
            Xn = X.copy(); move = rng.choice(M, max(1, int(round(f*len(M)))), replace=False)
            dest = rng.choice(len(vo), len(move), replace=False); Xn[move] = vo[dest]
            vo2, vt2 = vacant(B, Xn, sym); g = gaps(lat, Xn, q, sym, np.vstack([vo2, vt2]))
            Gs.append(np.nanmean(g)); Ps.append(np.mean(g < thr)); mins.append(np.nanmin(g))
        Gs = np.array(Gs)
        res['disordered'][str(f)] = {'G mean': float(Gs.mean()), 'G sd': float(Gs.std()), 'frac configs G < ordered': float(np.mean(Gs < res['ordered']['G'])),
                                     'P mean': float(np.mean(Ps)), 'g_min mean': float(np.mean(mins))}
    return res


def li3ycl6_ordered():
    """Experimental P-3m1 Li3YCl6 (ei3.cif): Y fully on the majority split site, Li ordering = lowest Ewald energy of 200 random."""
    from pymatgen.core import Structure, Lattice
    s = Structure.from_file(ROOT/'data/processed/unified/structures/ei3.cif'); rng = np.random.default_rng(SEED)
    fixed = [(sp, site.frac_coords) for site in s for sp, o in site.species.items() if o > 0.999]
    ysplit = [(site.frac_coords, o) for site in s for sp, o in site.species.items() if sp.symbol == 'Y' and o < 0.999]
    major = max(o for _, o in ysplit); ypos = [fc for fc, o in ysplit if abs(o - major) < 1e-3]
    lisites = [(site.frac_coords, o) for site in s for sp, o in site.species.items() if sp.symbol == 'Li' and o < 0.999]
    nli = int(round(sum(o for _, o in lisites)))
    base_sp = [str(sp) for sp, _ in fixed] + ['Y']*len(ypos); base_fc = [fc for _, fc in fixed] + list(ypos)
    best = None
    for _ in range(200):
        pick = rng.choice(len(lisites), nli, replace=False)
        st = Structure(s.lattice, base_sp + ['Li']*nli, base_fc + [lisites[i][0] for i in pick])
        ox = {'Li': 1, 'Y': 3, 'Cl': -1}; qv = np.array([ox[x.specie.symbol] for x in st])
        E = 0.5*qv @ Q.ewald_matrix(st.lattice.matrix, st.cart_coords) @ qv
        if best is None or E < best[0]: best = (E, st)
    return best[1]


def main():
    from pymatgen.core import Structure
    jobs = [('Li3ErCl6 (mp-676361)', Structure.from_file(ROOT/'experiments/screen21/cif/mp-676361.cif'), 'Er'),
            ('Li3YCl6 (exp. P-3m1, ordered)', li3ycl6_ordered(), 'Y'),
            ('Li3YBr6 (mp-1147619)', Structure.from_file(ROOT/'experiments/screen21/cif/mp-1147619.cif'), 'Y')]
    out = []
    for name, st, m in jobs:
        r = run(name, st, m); out.append(r)
        print(f"{name}: {r['n_atoms']} atoms, oct {r['n_oct']} (vac {r['n_vac_oct']}), tet {r['n_tet']} (vac {r['n_vac_tet']})")
        print(f"   ordered      G {r['ordered']['G']:+.3f} eV  P {r['ordered']['P']:.2f}  min {r['ordered']['g_min']:+.3f}")
        for f, d in r['disordered'].items():
            print(f"   f={f:4s}    G {d['G mean']:+.3f} ± {d['G sd']:.3f}  configs below ordered {d['frac configs G < ordered']:.2f}  P {d['P mean']:.2f}  min {d['g_min mean']:+.3f}")
    passed = all(r['disordered']['0.5']['frac configs G < ordered'] >= 0.8 and r['disordered']['0.5']['P mean'] > 0.25 for r in out[:2])
    (OUT/'gate0_results.json').write_text(json.dumps({'results': out, 'PASS (Li3ErCl6 and Li3YCl6)': passed}, indent=1, default=float))
    print('GATE 0 PASS:', passed)


if __name__ == '__main__':
    main()
