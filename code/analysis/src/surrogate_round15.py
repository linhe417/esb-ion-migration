"""Round 15 (pre-registered: experiments/surrogate15/protocol.md): C2 surrogate barrier
E(x) = q_m * sum_cations q_j erfc(r/rho)/r + lambda * sum_j max(0, r_ref,j - r)^2, NEB-free minimax path.

Run: experiments/feature_venv/bin/python -W ignore -m src.surrogate_round15
"""
import json
import zipfile
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .common import ROOT
from .uma_neb_inventory import read_poscar

OUT = ROOT/'experiments/surrogate15'
SI = ROOT/'experiments/uma_neb/si_csv'
ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
ANION_R = {'O': 1.40, 'S': 1.84, 'Se': 1.98, 'Te': 2.21, 'F': 1.33, 'Cl': 1.81, 'Br': 1.96, 'I': 2.20, 'N': 1.46}
R_ION = {'Li': 0.76, 'Na': 1.02, 'K': 1.38, 'Mg': 0.72}
Q_ION = {'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Mg': 2.0}
IONS = ['Li', 'Na', 'K', 'Mg']
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}
PROPS = json.loads((ROOT/'experiments/within_paper/element_props.json').read_text())
OXI = json.loads((ROOT/'experiments/coulomb14/oxidation.json').read_text())
CUT = {ion: pd.read_csv(SI/f'S5_{ion}.csv').set_index('Element')['1st_neigh_cutoff'].to_dict() for ion in IONS}
RHOS = (1.5, 2.0, 3.0)
REFS = ('deq', 'radii')
LAMS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, np.inf)
NSLICE = 11
RADII = np.arange(0.1, 1.51, 0.1)
ANGLES = np.deg2rad(np.arange(0, 360, 30))
NB = 2000


def combo_name(rho, ref, lam):
    return f'C2_r{rho:g}_{ref}_l{"inf" if np.isinf(lam) else f"{lam:g}"}'


def mic(frac_atoms, frac_pts, lat):
    d = frac_atoms[None, :, :] - frac_pts[:, None, :]; d -= np.round(d)
    return np.linalg.norm(d @ lat, axis=-1)


def compute(args):
    icsd, path, ion = args
    try:
        z = zipfile.ZipFile(ZIP)
        lat, f0, sp_l, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        sp = np.array(sp_l); cand = np.where(sp == ion)[0]
        dfa = f6 - f0; dfa -= np.round(dfa)
        k = int(cand[np.argmax(np.linalg.norm(dfa[cand] @ lat, axis=1))])
        keep = np.arange(len(sp)) != k
        fw, spw = f0[keep], sp[keep]
        x0 = f0[k]; h = dfa[k]
        H = h @ lat; L = np.linalg.norm(H); u = H/L
        a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(u, a); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        off = np.vstack([np.zeros(3)] + [r*(np.cos(t)*e1 + np.sin(t)*e2) for r in RADII for t in ANGLES])   # (181,3)
        X0 = x0 @ lat
        slices = np.arange(1, NSLICE + 1)/(NSLICE + 1)
        pts_c = np.vstack([X0[None] + 0*off[:1], X0[None] + H[None]] + [X0 + s*H + off for s in slices])  # 2 + 11*181
        pts_f = pts_c @ np.linalg.inv(lat)
        D = mic(fw, pts_f, lat)                                   # (npts, natoms)
        ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in spw])
        cat = np.array([e not in ANION_R for e in spw])
        # references
        cut = CUT[ion]; deq = {}
        for e in set(spw):
            c = cut.get(e)
            if c is None or not np.isfinite(c): continue
            m = spw == e; v = np.concatenate([D[0, m][D[0, m] <= c], D[1, m][D[1, m] <= c]])
            if len(v): deq[e] = float(v.mean())
        rref = {'deq': np.array([deq.get(e, np.nan) for e in spw]),
                'radii': np.array([R_ION[ion] + (R_ION[ion] if e == ion else ANION_R.get(e, PROPS.get(e, {}).get('average_ionic_radius_A') or np.nan))
                                   for e in spw])}
        npt = len(slices)*len(off)
        out = {'icsd': icsd, 'path': path, 'ion': ion, 'hop_A': float(L)}
        Es = {}
        for ref in REFS:
            rr = rref[ref]; ok = np.isfinite(rr)
            ov = np.where(ok[None, :], np.clip(rr[None, :] - D, 0, None), 0.0)
            Es[ref] = (ov**2).sum(1)
        for rho in RHOS:
            Dc = D[:, cat]; Ec = Q_ION[ion]*(q[cat][None, :]*erfc(Dc/rho)/Dc).sum(1)
            for ref, lam in product(REFS, LAMS):
                E = Es[ref] if np.isinf(lam) else Ec + lam*Es[ref]
                ends = (E[0] + E[1])/2
                grid = E[2:].reshape(len(slices), len(off))
                out[combo_name(rho, ref, lam)] = float(grid.min(1).max() - ends)
        return out
    except Exception as ex:
        return {'icsd': icsd, 'path': path, 'ion': ion, 'error': repr(ex)}


def macro_auc(low, s):
    return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))


def main():
    P = pd.read_csv(ROOT/'experiments/transfer_desc/paths.csv', dtype={'icsd': str})
    if 'error' not in P: P['error'] = np.nan
    P = P[P.error.isna() & ~(P.min_dist_mid_A < 0.8)]
    cache = OUT/'features.csv'
    if cache.exists():
        F = pd.read_csv(cache, dtype={'icsd': str})
    else:
        with Pool(5) as pool:
            F = pd.DataFrame(pool.map(compute, [(r.icsd, int(r.path), r.ion) for r in P.itertuples()], chunksize=8))
        F.to_csv(cache, index=False)
    combos = [c for c in F if c.startswith('C2_')]
    base = pd.read_csv(ROOT/'experiments/dd_free14/mapping.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'dd_free', 'map_status']]
    EC = pd.read_csv(ROOT/'experiments/coulomb14/features.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'dd_lin', 'Ec_lin_r2_withmob']]
    d = P[['icsd', 'path', 'ion', 'E_KRA']].merge(F, on=['icsd', 'path', 'ion']).merge(base, on=['icsd', 'path', 'ion'], how='left') \
        .merge(EC, on=['icsd', 'path', 'ion'], how='left')
    if 'error' in d: d = d[d.error.isna()]
    pairs = pd.read_csv(ROOT/'experiments/transfer_desc/E1_matched_pairs.csv', dtype={'icsd': str})
    disc = set(zip(pairs.ion, pairs.icsd))
    rng = np.random.default_rng(61120); dev_conf = set()
    for ion in IONS:
        conf = sorted(set(d[(d.ion == ion)].icsd) - {s for i, s in disc if i == ion})
        pick = rng.choice(conf, len(conf)//2, replace=False); dev_conf |= {(ion, s) for s in pick}
    d['split'] = ['dev' if ((i, s) in disc or (i, s) in dev_conf) else 'final' for i, s in zip(d.ion, d.icsd)]
    d.to_csv(OUT/'analysis_table.csv', index=False)
    summ = {'paths': len(d), 'split': {f'{a}|{b}': int(n) for (a, b), n in d.groupby(['split', 'ion']).size().items()},
            'final_dd_free_missing': int(d[(d.split == 'final')].dd_free.isna().sum())}
    # parameter selection on dev (all ions) and leave-one-ion-out
    dev = d[d.split == 'dev']
    score = {c: {ion: spearmanr(g[c], g.E_KRA).statistic for ion, g in dev.groupby('ion')} for c in combos}
    mean_score = {c: float(np.mean(list(v.values()))) for c, v in score.items()}
    best = max(mean_score, key=mean_score.get); summ['frozen'] = best; summ['dev_rho_frozen'] = score[best]
    summ['dev_top5'] = sorted(mean_score.items(), key=lambda kv: -kv[1])[:5]
    loio = {ion: max(combos, key=lambda c: np.mean([score[c][j] for j in IONS if j != ion])) for ion in IONS}
    summ['loio_choice'] = loio
    # final test
    fin = d[d.split == 'final']; rows = []; rng2 = np.random.default_rng(61121)
    for ion in IONS:
        g = fin[(fin.ion == ion)].dropna(subset=['dd_free', best]).reset_index(drop=True)
        y = g.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int); gg = g.icsd.to_numpy()
        ug = np.unique(gg); idx = {u: np.where(gg == u)[0] for u in ug}; diff = []
        for _ in range(NB):
            t = np.concatenate([idx[u] for u in rng2.choice(ug, len(ug))])
            diff.append(spearmanr(g[best].to_numpy()[t], y[t]).statistic - spearmanr(g.dd_free.to_numpy()[t], y[t]).statistic)
        r = {'ion': ion, 'paths': len(g), 'structures': len(ug), 'low_frac': low.mean(),
             'rho_C2': spearmanr(g[best], y).statistic, 'rho_dd_free': spearmanr(g.dd_free, y).statistic,
             'rho_Ec_lin': spearmanr(g.Ec_lin_r2_withmob, y).statistic, 'rho_dd_lin': spearmanr(g.dd_lin, y).statistic,
             'rho_diff_lo95': float(np.quantile(diff, .025)), 'rho_diff_hi95': float(np.quantile(diff, .975)),
             'AUC_C2': macro_auc(low, -g[best].to_numpy()), 'AUC_dd_free': macro_auc(low, -g.dd_free.to_numpy()),
             'AUC_Ec_lin': macro_auc(low, -g.Ec_lin_r2_withmob.to_numpy()), 'AUC_dd_lin': macro_auc(low, -g.dd_lin.to_numpy()),
             'rho_C2_loio': spearmanr(g[loio[ion]], y).statistic, 'AUC_C2_loio': macro_auc(low, -g[loio[ion]].to_numpy())}
        r['AUC_gain_vs_dd_free'] = r['AUC_C2'] - r['AUC_dd_free']
        r['clearly_stronger'] = bool(r['AUC_gain_vs_dd_free'] >= 5 and r['rho_diff_lo95'] > 0)
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/'final_results.csv', index=False)
    n_ok = int(R.clearly_stronger.sum()); summ['PASS_clearly_stronger(>=3 ions)'] = {'ions_ok': n_ok, 'pass': bool(n_ok >= 3)}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    pd.set_option('display.width', 260)
    print(json.dumps(summ, indent=1, default=str)); print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
