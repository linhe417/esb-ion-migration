"""Round 18 (pre-registered: experiments/combo18/protocol.md): Δd evaluated at the ESB-predicted TS, and the
rank-average combination with ESB. Geometry only.
Run: experiments/feature_venv/bin/python -W ignore -m src.combo18
"""
import json, zipfile
from itertools import product
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score
from .common import ROOT
from .uma_neb_inventory import read_poscar
from .c2_fast import _offsets, NSLICE, RHO, LAM
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION

OUT = ROOT/'experiments/combo18'; ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
SH = np.array(list(product((-1, 0, 1), repeat=3))); THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}; ESB = 'C2_r1.5_deq_l0.1'


def job(a):
    icsd, path, ion = a
    try:
        z = zipfile.ZipFile(ZIP)
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        sp = np.array(sp); cand = np.where(sp == ion)[0]
        df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
        x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; H = x1 - x0
        keep = np.arange(len(sp)) != k
        cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
        near = np.linalg.norm(cart - 0.5*(x0 + x1), axis=1) <= 0.5*np.linalg.norm(H) + 8.0; cart, el = cart[near], el[near]
        ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
        d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1)
        rref = np.full(len(el), np.nan); ref_mean, ref_nn = {}, {}
        for e in set(el):
            m = el == e
            ref_nn[e] = 0.5*(d0[m].min() + d1[m].min())
            c = CUT[ion].get(e)
            if c is None or not np.isfinite(c): continue
            v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
            if len(v): rref[m] = v.mean(); ref_mean[e] = v.mean()
        u = H/np.linalg.norm(H); off = _offsets(u); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
        pts = np.vstack([x0 + s*H + off for s in sl]); D2 = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3)
        ok = np.isfinite(rref)
        E = Q_ION[ion]*(q[cat][None]*erfc(D2[:, cat]/RHO)/D2[:, cat]).sum(1) + LAM*(np.clip(rref[ok][None] - D2[:, ok], 0, None)**2).sum(1)
        g = E.reshape(NSLICE, len(off)); si = int(np.argmax(g.min(1))); p = pts[si*len(off) + int(np.argmin(g[si]))]
        dp = np.linalg.norm(cart - p, axis=1)
        nearest = {e: dp[el == e].min() for e in set(el)}
        dd_mean = max([ref_mean[e] - nearest[e] for e in ref_mean] or [np.nan])
        dd_nn = max([ref_nn[e] - nearest[e] for e in ref_nn] or [np.nan])
        dd_mean_cat = max([ref_mean[e] - nearest[e] for e in ref_mean if e not in ANION_R] or [np.nan])
        return {'icsd': icsd, 'path': path, 'ion': ion, 'dd_esbts_mean': float(dd_mean), 'dd_esbts_nn': float(dd_nn), 'dd_esbts_mean_cat': float(dd_mean_cat)}
    except Exception as ex:
        return {'icsd': icsd, 'path': path, 'ion': ion, 'error': repr(ex)}


def auc(low, s): return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))
def rnk(x): return rankdata(x)/len(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    V = pd.read_csv(ROOT/'experiments/coulomb14/validation_pairs.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'S1_dd']]
    d = d.merge(V, on=['icsd', 'path', 'ion'], how='left')
    cache = OUT/'features.csv'
    if cache.exists(): F = pd.read_csv(cache, dtype={'icsd': str})
    else:
        with Pool(5) as p: F = pd.DataFrame(p.map(job, [(r.icsd, int(r.path), r.ion) for r in d.itertuples()], chunksize=16))
        F.to_csv(cache, index=False)
    d = d.merge(F, on=['icsd', 'path', 'ion'])
    summ = {'errors': int(F.get('error', pd.Series(dtype=object)).notna().sum()) if 'error' in F else 0}
    disc = d[d.S1_dd.notna()]
    pear = {v: float(np.mean([np.corrcoef(g.S1_dd, g[v])[0, 1] for _, g in disc.dropna(subset=[v]).groupby('ion')])) for v in ['dd_esbts_mean', 'dd_esbts_nn']}
    frozen = max(pear, key=pear.get); summ['ref_choice_pearson_vs_S1'] = pear; summ['frozen'] = frozen
    summ['dd_lin_pearson_vs_S1'] = float(np.mean([np.corrcoef(g.S1_dd, g.dd_lin)[0, 1] for _, g in disc.groupby('ion')]))
    rng = np.random.default_rng(61150); rows = []
    def bdiff(g, a, b, y):
        grp = g.icsd.to_numpy(); ug = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in ug}; v = []
        for _ in range(2000):
            t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); v.append(spearmanr(a[t], y[t]).statistic - spearmanr(b[t], y[t]).statistic)
        return np.quantile(v, [.025, .975])
    for ion, g in d[d.split == 'final'].groupby('ion'):
        g = g.dropna(subset=[frozen, ESB]).reset_index(drop=True); y = g.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int)
        comb = 0.5*(rnk(g[ESB]) + rnk(g[frozen])); r = {'ion': ion, 'paths': len(g), 'structures': g.icsd.nunique()}
        for nm, col in [('ESB', g[ESB].to_numpy()), ('dd_esbts', g[frozen].to_numpy()), ('dd_lin', g.dd_lin.to_numpy()), ('combo', comb)]:
            r[f'rho_{nm}'] = spearmanr(col, y).statistic; r[f'AUC_{nm}'] = auc(low, -col)
        r['P2_combo_minus_ESB_CI'] = bdiff(g, comb, g[ESB].to_numpy(), y).round(3).tolist()
        h = g.dropna(subset=['dd_free']).reset_index(drop=True); yh = h.E_KRA.to_numpy(); lowh = (yh < THR[ion]).astype(int)
        r['rho_dd_free_matched'] = spearmanr(h.dd_free, yh).statistic; r['rho_dd_esbts_matched'] = spearmanr(h[frozen], yh).statistic
        r['AUC_dd_free_matched'] = auc(lowh, -h.dd_free.to_numpy()); r['AUC_dd_esbts_matched'] = auc(lowh, -h[frozen].to_numpy())
        r['P1_ddesbts_minus_ddfree_CI'] = bdiff(h, h[frozen].to_numpy(), h.dd_free.to_numpy(), yh).round(3).tolist()
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/'final_results.csv', index=False)
    summ['P1_pass(>=3 ions)'] = int(sum(ci[0] > 0 for ci in R.P1_ddesbts_minus_ddfree_CI)) ; summ['P1_pass'] = summ['P1_pass(>=3 ions)'] >= 3
    summ['P2_pass(>=3 ions)'] = int(sum(ci[0] > 0 for ci in R.P2_combo_minus_ESB_CI)); summ['P2_pass'] = summ['P2_pass(>=3 ions)'] >= 3
    D = []
    for ion, g in disc.dropna(subset=[frozen, ESB]).groupby('ion'):
        g = g.reset_index(drop=True); y = g.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int); comb = 0.5*(rnk(g[ESB]) + rnk(g[frozen]))
        D.append({'ion': ion, 'rho_ESB': spearmanr(g[ESB], y).statistic, 'rho_dd_esbts': spearmanr(g[frozen], y).statistic, 'rho_dd_NEB': spearmanr(g.S1_dd, y).statistic,
                  'rho_combo': spearmanr(comb, y).statistic, 'AUC_ESB': auc(low, -g[ESB]), 'AUC_dd_esbts': auc(low, -g[frozen]), 'AUC_dd_NEB': auc(low, -g.S1_dd), 'AUC_combo': auc(low, -comb),
                  'combo_minus_ddNEB_CI': bdiff(g, comb, g.S1_dd.to_numpy(), y).round(3).tolist()})
    Dd = pd.DataFrame(D); Dd.to_csv(OUT/'discovery_descriptive.csv', index=False)
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 260); print(json.dumps(summ, indent=1, default=float)); print(R.round(3).to_string(index=False)); print(Dd.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
