"""Round 23 (pre-registered: experiments/neighbour23/protocol.md): k-nearest-neighbour truncation of the ESB steric term.
Run: experiments/feature_venv/bin/python -W ignore -m src.neighbour23
"""
import json
import zipfile
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import spearmanr

from .common import ROOT
from .uma_neb_inventory import read_poscar
from .c2_fast import _offsets, NSLICE, RHO, LAM
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from . import litraj20 as L20

OUT = ROOT/'experiments/neighbour23'
UMA_ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
SH = np.array(list(product((-1, 0, 1), repeat=3)))
KS = [1, 2, 3, 4, 6, 'all']
NB, SEED = 2000, 61180


def esb(E, no):
    g = E[2:].reshape(NSLICE, no); return float(g.min(1).max() - (E[0] + E[1])/2)


def ladder(D, el, rref, Ec, no):
    """Steric term truncated to the k largest overlaps (= k nearest atoms) per element, plus overall-k variants."""
    P = len(D); cums, allov = {}, []
    for e in set(el[np.isfinite(rref)]):
        m = el == e; O = np.clip(rref[m][None] - D[:, m], 0, None)**2
        cums[e] = np.cumsum(-np.sort(-O, axis=1), axis=1); allov.append(O)
    def es_k(k):
        return sum(c[:, -1] if k == 'all' else c[:, min(k, c.shape[1]) - 1] for c in cums.values()) if cums else np.zeros(P)
    out = {}
    for k in KS:
        Es = es_k(k); out[f'steric_k{k}'] = esb(Es, no); out[f'full_k{k}'] = esb(Ec + LAM*Es, no)
    E2 = sum((c[:, 1] - c[:, 0]) if c.shape[1] > 1 else np.zeros(P) for c in cums.values()) if cums else np.zeros(P)
    out['steric_2nd_only'] = esb(E2, no); out['full_2nd_only'] = esb(Ec + LAM*E2, no)
    if allov:
        ca = np.cumsum(-np.sort(-np.hstack(allov), axis=1), axis=1)
        for k in [1, 2]:
            out[f'steric_overall_k{k}'] = esb(ca[:, k - 1], no); out[f'full_overall_k{k}'] = esb(Ec + LAM*ca[:, k - 1], no)
    return out


def finish(pts, cart, el, rref, q, cat, qm, no):
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3)
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/RHO)/D[:, cat]).sum(1)
    return ladder(D, el, rref, Ec, no)


def refs(cart, el, x0, x1, cut):
    d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1); rref = np.full(len(el), np.nan)
    for e in set(el):
        c = cut.get(e)
        if c is None or not np.isfinite(c): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
        if len(v): rref[m] = v.mean()
    return rref


def grid(x0, H):
    L = np.linalg.norm(H); off = _offsets(H/L); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    return np.vstack([x0[None], x0[None] + H] + [x0 + s*H + off for s in sl]), len(off)


def uma_job(a):
    icsd, path, ion = a
    try:
        z = zipfile.ZipFile(UMA_ZIP)                       # geometry exactly as src/esb_ablation.job
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        sp = np.array(sp); cand = np.where(sp == ion)[0]
        df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
        x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; H = x1 - x0; L = np.linalg.norm(H)
        keep = np.arange(len(sp)) != k
        cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
        near = np.linalg.norm(cart - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
        pts, no = grid(x0, H)
        return {'icsd': icsd, 'path': path, 'ion': ion, **finish(pts, cart, el, refs(cart, el, x0, x1, CUT[ion]), q, cat, Q_ION[ion], no)}
    except Exception as ex:
        return {'icsd': icsd, 'path': path, 'ion': ion, 'error': repr(ex)}


def litraj_job(edge):
    try:
        z = zipfile.ZipFile(L20.ZIP)                       # geometry exactly as src/litraj20.job
        init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode())
        lat, sp, p0, _ = init[0]; k, x0, x1 = L20.mover(init)
        H = x1 - x0; L = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1); keep = np.arange(len(sp)) != k
        cart, nimg = L20.cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); el = np.tile(sp[keep], nimg)
        near = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = L20.OXI[edge]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in L20.ANIONS for e in el])
        pts, no = grid(x0, H)
        return {'edge_id': edge, **finish(pts, cart, el, refs(cart, el, x0, x1, L20.CUT), q, cat, 1.0, no)}
    except Exception as ex:
        return {'edge_id': edge, 'error': repr(ex)}


def rho(x, y):
    m = np.isfinite(x) & np.isfinite(y); return spearmanr(x[m], y[m]).statistic


def boot_gap(v_all, v_k2, y, grp):
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(SEED); out = []
    for _ in range(NB):
        t = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))]); out.append(rho(v_all[t], y[t]) - rho(v_k2[t], y[t]))
    return tuple(np.quantile(out, [.025, .975]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    V = pd.read_csv(ROOT/'experiments/coulomb14/validation_pairs.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'S1_dd']]
    d = d.merge(V, on=['icsd', 'path', 'ion'], how='left')
    fu = OUT/'features_uma.csv'
    if fu.exists(): F = pd.read_csv(fu, dtype={'icsd': str})
    else:
        with Pool(5) as p: F = pd.DataFrame(p.map(uma_job, [(r.icsd, int(r.path), r.ion) for r in d.itertuples()], chunksize=16))
        F.to_csv(fu, index=False)
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    fl = OUT/'features_litraj.csv'
    if fl.exists(): G = pd.read_csv(fl)
    else:
        with Pool(5) as p: G = pd.DataFrame(p.map(litraj_job, lt.edge_id.tolist(), chunksize=8))
        G.to_csv(fl, index=False)
    d = d.merge(F, on=['icsd', 'path', 'ion']); lt = lt.merge(G, on='edge_id')
    A = pd.read_csv(ROOT/'experiments/esb_ablation/features.csv', dtype={'icsd': str})
    chk = d.merge(A[['icsd', 'path', 'ion', 'full', 'steric_only']], on=['icsd', 'path', 'ion'])
    summ = {'errors_uma': int(F.error.notna().sum()) if 'error' in F else 0, 'errors_litraj': int(G.error.notna().sum()) if 'error' in G else 0,
            'check_uma_full_k_all_vs_round19 (Spearman)': rho(chk.full_kall.to_numpy(), chk.full.to_numpy()),
            'check_uma_steric_k_all_vs_round19': rho(chk.steric_kall.to_numpy(), chk.steric_only.to_numpy()),
            'check_litraj_full_k_all_vs_round20': rho(lt.full_kall.to_numpy(), lt.ESB.to_numpy()),
            'check_litraj_steric_k_all_vs_round20': rho(lt.steric_kall.to_numpy(), lt.ESB_steric_only.to_numpy())}
    cols = [f'{f}_k{k}' for f in ['steric', 'full'] for k in KS] + ['steric_2nd_only', 'full_2nd_only', 'steric_overall_k1', 'steric_overall_k2',
                                                                   'full_overall_k1', 'full_overall_k2']
    sets = [('UMA final (held-out)', d[d.split == 'final'], 'E_KRA', 'icsd', 'dd_lin', 'Δd_lin'),
            ('UMA discovery (authors KRA)', d[d.S1_dd.notna()], 'E_KRA', 'icsd', 'S1_dd', 'Δd at NEB TS'),
            ('LiTraj (DFT)', lt.assign(ion='Li'), 'em_dft', 'material_id', 'dd_NEB', 'Δd at DFT-NEB TS')]
    rows = []
    for nm, s, ycol, gcol, ddcol, ddlab in sets:
        for ion, g in s.groupby('ion'):
            y = g[ycol].to_numpy(float); r = {'set': nm, 'ion': ion, 'n': len(g), 'baseline': ddlab, 'rho_baseline': rho(g[ddcol].to_numpy(float), y)}
            for c in cols: r[c] = rho(g[c].to_numpy(float), y)
            for fam in ['steric', 'full']:
                gap = r[f'{fam}_kall'] - r[f'{fam}_k1']
                r[f'{fam}_gap_all_minus_k1'] = gap
                r[f'{fam}_R2'] = (r[f'{fam}_k2'] - r[f'{fam}_k1'])/gap if gap >= 0.02 else np.nan
                r[f'{fam}_R3'] = (r[f'{fam}_k3'] - r[f'{fam}_k1'])/gap if gap >= 0.02 else np.nan
                lo, hi = boot_gap(g[f'{fam}_kall'].to_numpy(float), g[f'{fam}_k2'].to_numpy(float), y, g[gcol].to_numpy())
                r[f'{fam}_all_minus_k2'] = r[f'{fam}_kall'] - r[f'{fam}_k2']; r[f'{fam}_all_minus_k2_lo95'] = lo; r[f'{fam}_all_minus_k2_hi95'] = hi
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/'ladder_results.csv', index=False)
    fin = R[R.set == 'UMA final (held-out)']; lit = R[R.set == 'LiTraj (DFT)'].iloc[0]
    mean_gap = (fin.steric_kall - fin.steric_k1).mean()
    mean_R2 = ((fin.steric_k2 - fin.steric_k1).mean())/mean_gap if mean_gap >= 0.02 else np.nan
    with_gap = fin.steric_R2.dropna()
    verdict = ('supported' if (mean_R2 >= 0.8 and lit.steric_R2 >= 0.8 and (with_gap >= 0.8).sum() >= 3) else
               'partially supported' if mean_R2 >= 0.5 else 'not supported')
    summ.update({'UMA final mean R2 (steric ladder)': mean_R2, 'UMA final per-ion R2': fin.set_index('ion').steric_R2.to_dict(),
                 'LiTraj R2 (steric ladder)': lit.steric_R2, 'verdict H': verdict,
                 'UMA final mean R2 (full ladder, descriptive)': ((fin.full_k2 - fin.full_k1).mean())/(fin.full_kall - fin.full_k1).mean(),
                 'LiTraj R2 (full ladder, descriptive)': lit.full_R2})
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60)
    print(json.dumps(summ, indent=1, default=float))
    show = ['set', 'ion', 'n', 'rho_baseline'] + [f'steric_k{k}' for k in KS] + ['steric_2nd_only', 'steric_overall_k1', 'steric_overall_k2', 'steric_R2',
                                                                             'steric_all_minus_k2_lo95', 'steric_all_minus_k2_hi95']
    print(R[show].round(3).to_string(index=False))
    show2 = ['set', 'ion'] + [f'full_k{k}' for k in KS] + ['full_2nd_only', 'full_R2', 'full_all_minus_k2_lo95', 'full_all_minus_k2_hi95']
    print(R[show2].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
