"""Halide disorder, gate 1a (pre-registered: experiments/halide35/gate0_protocol.md, "第 1a 关"): single-temperature
mini MD of ordered vs Y-M2/M3-disordered Li3YCl6 (2x2x1 supercell), two seeds each.
  experiments/sim_venv/bin/python -W ignore -m src.gate1a_halide build
  MD_THREADS=2 experiments/sim_venv/bin/python -W ignore -m src.gate1a_halide worker     (x2)
  experiments/sim_venv/bin/python -W ignore -m src.gate1a_halide report
"""
import json
import sys

import numpy as np

from .common import ROOT
from . import gate0b_halide as G
from . import md33 as M
from . import qeq34 as Q

OUT = ROOT/'experiments/halide35/md'; T = 850
RUNS = {'lyc-11': 'ordered', 'lyc-12': 'ordered', 'lyc-21': 'disordered', 'lyc-22': 'disordered'}
M.CIF = OUT/'cifs'; M.OUT = OUT                                   # redirect md33 inputs/outputs to this experiment
M.NAME.update({k: f'Li3YCl6 {v}' for k, v in RUNS.items()})


def build():
    from pymatgen.core import Structure, Lattice
    G.SC = (2, 2, 1); lat, F, fq, m2, m3, li = G.sites(); rng = np.random.default_rng(64800)
    P = np.vstack([F, m2, m3, li]); nF, nM, nL = len(F), len(m2), len(li)
    Phi = Q.K*Q.ewald_matrix(lat, P); iL = np.arange(nF + 2*nM, nF + 2*nM + nL); Phi_ll = Phi[np.ix_(iL, iL)]
    n_li = int(round(nL*(0.87538 + 0.62462)/2))
    fsym = []
    from pymatgen.core import Structure as S0
    s0 = S0.from_file(ROOT/'data/processed/unified/structures/ei3.cif'); s0.make_supercell(G.SC)
    for site in s0:
        for sp, o in site.species.items():
            if o > 0.999: fsym.append(sp.symbol)
    assert len(fsym) == nF
    on3_dis = np.zeros(nM, bool); on3_dis[rng.choice(nM, 3, replace=False)] = True
    (OUT/'cifs').mkdir(parents=True, exist_ok=True); info = {}
    for kind, on3 in [('ordered', np.zeros(nM, bool)), ('disordered', on3_dis)]:
        q = np.zeros(len(P)); q[:nF] = fq; q[nF:nF + nM][~on3] = 3.0; q[nF + nM:nF + 2*nM][on3] = 3.0
        phi_ext = Phi[np.ix_(iL, np.arange(len(P)))] @ q; best = None
        for _ in range(5):
            occ, pot = G.anneal(Phi_ll, phi_ext, n_li, rng); E = phi_ext[occ].sum() + 0.5*Phi_ll[np.ix_(occ, occ)].sum()
            if best is None or E < best[0]: best = (E, occ)
        pos = list(F) + list(m2[~on3]) + list(m3[on3]) + list(li[best[1]]); sym = fsym + ['Y']*nM + ['Li']*int(best[1].sum())
        st = Structure(Lattice(lat), sym, pos, coords_are_cartesian=True)
        for mid, k in RUNS.items():
            if k == kind: st.to(filename=str(OUT/'cifs'/f'{mid}.cif'))
        info[kind] = {'composition': str(st.composition), 'n_atoms': len(st), 'Y_on_M3_columns': int(on3.sum()), 'E_ewald_Li_part_eV': float(best[0])}
    (OUT/'build_info.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


def worker():
    M.setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device='cpu', verbose=False); lock = OUT/'locks'; lock.mkdir(parents=True, exist_ok=True)
    for mid in RUNS:
        if (OUT/f'mini_{mid}_{T}.json').exists() or not M.take_lock(lock/f'{mid}.lock'): continue
        r = M.run_md(mid, T, model, prod_ps=M.MINI_PROD, eq_ps=M.MINI_EQ, prefix='mini_', width=M.MINI_WIDTH)
        print(f"{mid} {RUNS[mid]}: D {r['D_cm2_s']:.2e} msdLi {r['msd_Li_end_A2']:.2f} msdFW {r['msd_fw_end_A2']:.2f} | {r['n_atoms']} atoms", flush=True)


def report():
    R = {}
    for mid, kind in RUNS.items():
        melted, el, r = M.elem_melt('mini_', mid, T)
        R[mid] = {'kind': kind, 'D': r['D_cm2_s'], 'msd_Li': r['msd_Li_end_A2'], 'melted_new_rule': melted, 'elements': el}
    Do = [R[m]['D'] for m in R if R[m]['kind'] == 'ordered']; Dd = [R[m]['D'] for m in R if R[m]['kind'] == 'disordered']
    ratio = np.mean(Dd)/np.mean(Do) if np.mean(Do) > 0 else float('inf')
    any_melt = any(R[m]['melted_new_rule'] for m in R)
    out = {'runs': R, 'ratio mean(D_dis)/mean(D_ord)': float(ratio), 'min(D_dis) > max(D_ord)': bool(min(Dd) > max(Do)),
           'any melted (void, rerun at 700 K)': any_melt, 'CONTINUE': bool((not any_melt) and min(Dd) > max(Do) and ratio >= 2)}
    (OUT.parent/'gate1a_results.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'build': build, 'worker': worker, 'report': report}[sys.argv[1]]()
