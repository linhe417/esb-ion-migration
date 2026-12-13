"""Round 57: within-material NEB prioritization (protocol: code/protocols/withinmat57/protocol.md).
  python3 code/analysis/src/withinmat57.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'code/results/withinmat57'; TOL = 0.02; SCORES = ['ESB', 'hop_A', 'dd']


def expected_k(score, target):
    """Expected position of the first target hop when hops are taken in ascending score, ties broken at random."""
    best = np.inf
    for t in np.where(target)[0]:
        lower = (score < score[t]).sum(); tie = (score == score[t]).sum()   # tie includes t itself
        # several targets inside one tie group: expected first among them; approximated per target, min over targets
        tg = ((score == score[t]) & target).sum()
        k = lower + (tie + 1)/(tg + 1)
        best = min(best, k)
    return best


def p_top1(score, target):
    m = score.min(); g = score == m
    return (g & target).sum()/g.sum()


def random_k(n, m):
    return (n + 1)/(m + 1)


def units():
    D = pd.read_csv(ROOT/'code/results/jctc_figs/barriers.csv')
    D = D[D.set.isin(['UMA-final', 'LiTraj'])].copy()
    D['sid'] = np.where(D.set == 'UMA-final', D.id.astype(str).str.split('|').str[0], D.id.astype(str).str.split('_').str[0])
    rows = []
    for (st, sid, ion), g in D.groupby(['set', 'sid', 'ion']):
        g = g.dropna(subset=['y'] + SCORES)
        n = len(g)
        if n < 3: continue
        y = g.y.values; tgt = y <= y.min() + TOL; m = tgt.sum()
        r = {'set': st, 'sid': sid, 'ion': ion, 'n': n, 'n_target': int(m), 'c_random': (random_k(n, m) - 1)/(n - 1),
             'top1_random': m/n}
        for s in SCORES:
            x = g[s].values.astype(float)
            r[f'c_{s}'] = (expected_k(x, tgt) - 1)/(n - 1); r[f'top1_{s}'] = p_top1(x, tgt)
            r[f'rho_{s}'] = spearmanr(x, y)[0] if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True); U = units(); U.to_csv(OUT/'units.csv', index=False)
    res = {}
    for st, g in U.groupby('set'):
        rng = np.random.default_rng(57); B = rng.integers(0, len(g), (2000, len(g)))
        r = {'n_materials': len(g), 'n_hops': int(g.n.sum()), 'median_hops': float(g.n.median()),
             'mean_c': {s: float(g[f'c_{s}'].mean()) for s in SCORES + ['random']},
             'top1': {s: float(g[f'top1_{s}'].mean()) for s in SCORES + ['random']},
             'mean_rho': {s: float(g[f'rho_{s}'].mean()) for s in SCORES}, 'diff': {}}
        for s in ['random', 'hop_A', 'dd']:
            d = (g[f'c_{s}'] - g.c_ESB).values; bs = d[B].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
            r['diff'][s] = {'mean': float(d.mean()), 'ci95': [float(lo), float(hi)],
                            'verdict': 'ESB better' if lo > 0 else ('ESB worse' if hi < 0 else 'tie')}
        res[st] = r
    res['main_claim'] = all(res[s]['diff']['random']['verdict'] == 'ESB better' for s in ['UMA-final', 'LiTraj'])
    (OUT/'results.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
