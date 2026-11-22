"""Round 17a evaluation (pre-registered: experiments/paper_checks17/protocol.md).
Run: experiments/feature_venv/bin/python -W ignore -m src.paper_checks17_a_eval
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .common import ROOT

OUT = ROOT/'experiments/paper_checks17'
NB = 5000
SEED = 61126
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}


def main():
    S = pd.read_csv(OUT/'s4_overlap.csv', dtype={'icsd': str})
    X = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT/'struct').glob('*.json'))])
    dd = {}
    for ic in S.icsd:
        r = json.loads((ROOT/'experiments/dd_free14/json'/f'{ic}.json').read_text())
        dd[ic] = {int(k): v for k, v in r.get('dim_path', {}).items()}.get(3, np.nan)
    d = S[['icsd', 'Chemistry', 'Category', '3D_barrier', '3D_distance_deviation']].rename(
        columns={'Chemistry': 'ion_s4', '3D_barrier': 'E3D', '3D_distance_deviation': 'dd3D_author'}).merge(X, on='icsd')
    d['dd3D_ddfast'] = d.icsd.map(dd)
    for c in ['E3D', 'dd3D_author']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    summ = {'overlap': len(S), 'excluded_ion_mismatch': d[d.ion_s4 != d.ion].icsd.tolist(),
            'errors': d[d.get('error', pd.Series(index=d.index)).notna()].icsd.tolist() if 'error' in d else []}
    d = d[(d.ion_s4 == d.ion) & d.E3D.notna()].copy()
    if 'error' in d: d = d[d.error.isna()]
    for c in ['C2_3D', 'Ec_3D', 'hop_3D', 'dd3D_author', 'dd3D_ddfast']:
        summ[f'nonpercolating_{c}'] = int(d[c].isna().sum())
        d[c] = d.groupby('ion')[c].transform(lambda s: s.fillna(s.max()))
    d.to_csv(OUT/'17a_table.csv', index=False)
    summ['n'] = len(d); summ['by_ion'] = d.ion.value_counts().to_dict()
    summ['check_rho_author_vs_ddfast_dd3D'] = {ion: float(spearmanr(g.dd3D_author, g.dd3D_ddfast).statistic) for ion, g in d.groupby('ion')}
    desc = ['C2_3D', 'dd3D_author', 'dd3D_ddfast', 'hop_3D', 'Ec_3D']
    rng = np.random.default_rng(SEED)

    def stats(z):
        out = {}
        for c in desc: out[c] = spearmanr(z[c], z.E3D).statistic
        w = {}
        for c in desc:
            vals, ns = [], []
            for ion, g in z.groupby('ion'):
                if len(g) >= 5 and g[c].nunique() > 1: vals.append(spearmanr(g[c], g.E3D).statistic); ns.append(len(g))
            w[c] = np.average(vals, weights=ns) if vals else np.nan
        return out, w
    pooled, within = stats(d)
    B = []
    groups = {ion: np.where(d.ion.to_numpy() == ion)[0] for ion in d.ion.unique()}
    for _ in range(NB):
        t = np.concatenate([rng.choice(ix, len(ix)) for ix in groups.values()])   # resample structures within ion
        B.append(stats(d.iloc[t]))
    Bp = {c: np.array([b[0][c] for b in B]) for c in desc}; Bw = {c: np.array([b[1][c] for b in B]) for c in desc}
    diff = Bw['C2_3D'] - Bw['dd3D_author']
    lo, hi = np.nanquantile(diff, [.025, .975])
    summ['PRIMARY within-ion rho(C2_3D) - rho(dd3D_author)'] = {'point': float(within['C2_3D'] - within['dd3D_author']), 'lo95': float(lo), 'hi95': float(hi),
                                                               'verdict': 'C2 stronger' if lo > 0 else ('Δd stronger' if hi < 0 else 'tie')}
    summ['within_ion_rho'] = {c: [float(within[c]), float(np.nanquantile(Bw[c], .025)), float(np.nanquantile(Bw[c], .975))] for c in desc}
    summ['pooled_rho'] = {c: [float(pooled[c]), float(np.nanquantile(Bp[c], .025)), float(np.nanquantile(Bp[c], .975))] for c in desc}
    per = []
    for ion, g in d.groupby('ion'):
        low = (g.E3D < THR[ion]).astype(int)
        r = {'ion': ion, 'n': len(g), 'low_frac': low.mean()}
        for c in desc:
            r[f'rho_{c}'] = spearmanr(g[c], g.E3D).statistic
            if 0 < low.sum() < len(low): r[f'AUC_{c}'] = 50*(average_precision_score(low, -g[c]) + average_precision_score(1-low, g[c]))
        per.append(r)
    P = pd.DataFrame(per); P.to_csv(OUT/'17a_per_ion.csv', index=False)
    (OUT/'17a_summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 250)
    print(json.dumps(summ, indent=1, default=float)); print(P.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
