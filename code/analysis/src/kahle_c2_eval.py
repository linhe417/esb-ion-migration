"""Round 16 evaluation (pre-registered: experiments/kahle_c2/protocol.md).
Run: experiments/feature_venv/bin/python -W ignore -m src.kahle_c2_eval
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

from .common import ROOT

OUT = ROOT/'experiments/kahle_c2'
NB = 5000
SEED = 61124
DESC = ['C2_3D', 'dd_3D', 'hop_3D', 'Ec_3D']


def macro_auc(low, s):
    return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))


def resid(v, z):
    rv, rz = rankdata(v), rankdata(z); X = np.c_[np.ones(len(rv)), rz]
    return rv - X @ np.linalg.lstsq(X, rv, rcond=None)[0]


def main():
    D = pd.read_csv(OUT/'diffusion.csv')
    D = D[D.D_cm2_s > 0]
    t1000 = D[D.T_K == 1000].groupby('name').D_cm2_s.mean().rename('D1000')
    X = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT/'desc').glob('*.json'))])
    d = X.merge(t1000, left_on='name', right_index=True)
    d['logD'] = np.log10(d.D1000)
    summ = {'structures_with_D1000': int(len(d)), 'nonpositive_D_rows_dropped': int((pd.read_csv(OUT/'diffusion.csv').D_cm2_s <= 0).sum()),
            'errors': X[[c for c in X if c.endswith('_error')]].notna().sum().to_dict() if any(c.endswith('_error') for c in X) else {}}
    for c in DESC:
        n_np = int(d[c].isna().sum()); summ[f'nonpercolating_{c}'] = n_np
        d[c] = d[c].fillna(d[c].max())
    d.to_csv(OUT/'analysis_table.csv', index=False)
    y = d.logD.to_numpy(); fast = (y >= np.median(y)).astype(int)
    summ['logD_quantiles'] = d.logD.quantile([0, .25, .5, .75, 1]).round(2).to_dict()
    rng = np.random.default_rng(SEED); n = len(d); B = {c: [] for c in DESC}; P = []
    for _ in range(NB):
        t = rng.integers(0, n, n)
        for c in DESC: B[c].append(spearmanr(d[c].to_numpy()[t], y[t]).statistic)
        P.append(np.corrcoef(resid(d.C2_3D.to_numpy()[t], d.dd_3D.to_numpy()[t]), resid(y[t], d.dd_3D.to_numpy()[t]))[0, 1])
    B = {c: np.array(v) for c, v in B.items()}
    rows = []
    for c in DESC:
        rows.append({'descriptor': c, 'rho_vs_logD': spearmanr(d[c], y).statistic, 'lo95': np.nanquantile(B[c], .025),
                     'hi95': np.nanquantile(B[c], .975), 'macro_AUCPR_median_split': macro_auc(fast, -d[c].to_numpy())})
    R = pd.DataFrame(rows); R.to_csv(OUT/'results.csv', index=False)
    diff = np.abs(B['C2_3D']) - np.abs(B['dd_3D'])
    summ['PRIMARY |rho(C2_3D)| - |rho(dd_3D)|'] = {'point': float(abs(R.set_index('descriptor').rho_vs_logD['C2_3D']) - abs(R.set_index('descriptor').rho_vs_logD['dd_3D'])),
                                                    'lo95': float(np.nanquantile(diff, .025)), 'hi95': float(np.nanquantile(diff, .975)),
                                                    'pass': bool(np.nanquantile(diff, .025) > 0)}
    dh = np.abs(B['C2_3D']) - np.abs(B['hop_3D'])
    summ['secondary |rho(C2_3D)| - |rho(hop_3D)|'] = {'lo95': float(np.nanquantile(dh, .025)), 'hi95': float(np.nanquantile(dh, .975))}
    summ['secondary partial rho(C2_3D, logD | dd_3D)'] = {'point': float(np.corrcoef(resid(d.C2_3D, d.dd_3D), resid(y, d.dd_3D))[0, 1]),
                                                           'lo95': float(np.nanquantile(P, .025)), 'hi95': float(np.nanquantile(P, .975))}
    # descriptive: Arrhenius Ea for the multi-temperature subset
    ea = []
    for nm, g in D.groupby('name'):
        g = g.groupby('T_K').D_cm2_s.mean()
        if len(g) >= 3:
            sl = np.polyfit(1/g.index.to_numpy(float), np.log(g.to_numpy()), 1)[0]; ea.append({'name': nm, 'Ea_eV': -sl*8.617e-5})
    E = pd.DataFrame(ea).merge(d, on='name') if ea else pd.DataFrame()
    if len(E) >= 8:
        summ['descriptive_Ea_subset'] = {'n': len(E), **{f'rho_{c}_vs_Ea': float(spearmanr(E[c], E.Ea_eV).statistic) for c in DESC}}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 200)
    print(json.dumps(summ, indent=1, default=float)); print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
