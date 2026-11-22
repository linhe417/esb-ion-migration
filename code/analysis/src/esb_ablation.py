"""ESB v1.0 ablations (descriptive; experiments/esb_spec/ESB_spec_v1.md). One pass per path, 7 variants.
Run: experiments/feature_venv/bin/python -W ignore -m src.esb_ablation
"""
import json, zipfile
from itertools import product
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import erfc
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from .common import ROOT
from .uma_neb_inventory import read_poscar
from .c2_fast import _offsets, NSLICE, RHO, LAM
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION

OUT = ROOT/'experiments/esb_ablation'; ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
SH = np.array(list(product((-1, 0, 1), repeat=3))); THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}
VARIANTS = ['full', 'elec_only', 'steric_only', 'straight_path', 'nearest_cation', 'unit_charge', 'no_mobile_in_elec']


def job(a):
    icsd, path, ion = a
    try:
        z = zipfile.ZipFile(ZIP)
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        sp = np.array(sp); cand = np.where(sp == ion)[0]
        df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
        x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; H = x1 - x0; L = np.linalg.norm(H)
        keep = np.arange(len(sp)) != k
        cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
        near = np.linalg.norm(cart - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el]); mob = el == ion
        d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1); rref = np.full(len(el), np.nan)
        for e in set(el):
            c = CUT[ion].get(e)
            if c is None or not np.isfinite(c): continue
            m = el == e; v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
            if len(v): rref[m] = v.mean()
        off = _offsets(H/L); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); no = len(off)
        pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
        D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3)
        ok = np.isfinite(rref); Es = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
        def coul(mask, qq, qm): return qm*(qq[mask][None]*erfc(D[:, mask]/RHO)/D[:, mask]).sum(1)
        Ec = coul(cat, q, Q_ION[ion])
        Dn = np.where(cat[None], D, np.inf); jn = Dn.argmin(1); rn = Dn[np.arange(len(D)), jn]
        Enn = Q_ION[ion]*q[jn]*erfc(rn/RHO)/rn
        Eunit = coul(cat, np.ones(len(q)), 1.0); Enomob = coul(cat & ~mob, q, Q_ION[ion])
        def esb(E, straight=False):
            g = E[2:].reshape(NSLICE, no); top = g[:, 0] if straight else g.min(1)
            return float(top.max() - (E[0] + E[1])/2)
        Ef = Ec + LAM*Es
        return {'icsd': icsd, 'path': path, 'ion': ion, 'full': esb(Ef), 'elec_only': esb(Ec), 'steric_only': esb(Es),
                'straight_path': esb(Ef, True), 'nearest_cation': esb(Enn + LAM*Es), 'unit_charge': esb(Eunit + LAM*Es),
                'no_mobile_in_elec': esb(Enomob + LAM*Es)}
    except Exception as ex:
        return {'icsd': icsd, 'path': path, 'ion': ion, 'error': repr(ex)}


def auc(low, s): return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))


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
    print('errors', int(F.get('error', pd.Series(dtype=object)).notna().sum()) if 'error' in F else 0,
          '| fast full vs round-15 ESB Spearman', round(spearmanr(d.full, d['C2_r1.5_deq_l0.1']).statistic, 4))
    rows = []
    for setname, sub in [('final (held-out)', d[d.split == 'final']), ('discovery (authors KRA)', d[d.S1_dd.notna()])]:
        for ion, g in sub.groupby('ion'):
            y = g.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int); r = {'set': setname, 'ion': ion, 'paths': len(g)}
            for v in VARIANTS + ['dd_lin'] + (['S1_dd'] if setname.startswith('discovery') else []):
                m = g[v].notna(); r[f'rho_{v}'] = spearmanr(g.loc[m, v], y[m]).statistic; r[f'auc_{v}'] = auc(low[m], -g.loc[m, v].to_numpy())
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/'ablation_results.csv', index=False)
    pd.set_option('display.width', 250)
    for setname, g in R.groupby('set', sort=False):
        cols = [c for c in R if c.startswith('rho_') and g[c].notna().any()]
        t = g.set_index('ion')[cols].T; t['mean'] = t.mean(1); t.index = [c[4:] for c in t.index]
        a = g.set_index('ion')[[c.replace('rho_', 'auc_') for c in cols]].T; a['mean'] = a.mean(1); a.index = [c[4:] for c in a.index]
        print(f'\n== {setname}: Spearman rho'); print(t.round(3).to_string()); print(f'== {setname}: macro AUC-PR'); print(a.round(1).to_string())


if __name__ == '__main__':
    main()
