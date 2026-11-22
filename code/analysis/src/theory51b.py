"""Round 51b (pre-registered addendum in experiments/theory51/protocol.md): is P1 (m | Cmax) explained by electrostatics or hop length?
  experiments/feature_venv/bin/python -W ignore -m src.theory51b
"""
import json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from .c2_fast import NSLICE
from .novel26 import NO
from . import components25 as C25
from . import theory51 as T

OUT = T.OUT


def ts_index(s):
    E = s['Ec_t'] + 0.1*s['Es_t']; n = len(E); g = E[:, 2:].reshape(n, NSLICE, NO)
    st = g.min(2).argmax(1); kt = g.argmin(2)[np.arange(n), st]; return 2 + st*NO + kt


def partial_multi(y, a, Z):
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(Z).all(1)
    if m.sum() < 8 + Z.shape[1]: return np.nan, 0
    cols = [np.ones(m.sum())] + [rankdata(z) if len(np.unique(z)) > 2 else z for z in Z[m].T]
    X = np.column_stack(cols); R = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    u, v = R(rankdata(y[m])), R(rankdata(a[m]))
    if u.std() < 1e-12 or v.std() < 1e-12: return np.nan, 0
    return float(np.corrcoef(u, v)[0, 1]), int(m.sum())


def pooled(y, a, Z, ion, idx=None):
    if idx is not None: y, a, Z, ion = y[idx], a[idx], Z[idx], ion[idx]
    r = []
    for i in np.unique(ion):
        k = ion == i; Zi = Z[k]; keep = [j for j in range(Zi.shape[1]) if np.nanstd(Zi[:, j]) > 0]
        r.append(partial_multi(y[k], a[k], Zi[:, keep]))
    r = [(p, n) for p, n in r if np.isfinite(p)]
    return sum(p*n for p, n in r)/sum(n for _, n in r) if r else np.nan


def main():
    S = C25.load_sets(); T.attach(S); out = {}; sets = ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']
    for nm in sets:
        s = S[nm]; q = T.ts_quantities(s); ix = ts_index(s); r_ = np.arange(len(ix))
        Ecb = s['Ec_t'][r_, ix] - 0.5*(s['Ec_t'][:, 0] + s['Ec_t'][:, 1])
        t = s['t']; hop = t.hop_A.to_numpy(float); y, ion, grp = s['y'], s['ion'], s['grp']
        Z1 = np.column_stack([q['Cmax'], Ecb, hop]); r = {'n': len(y), 'has chem': 'chem' in t}
        r['P1 original (m | Cmax)'] = T.pooled_partial(y, q['m'], q['Cmax'], ion)
        r['M1 partial rho(y, m | Cmax, Ecb, hop)'] = {'est': pooled(y, q['m'], Z1, ion), '95%': T.boot(lambda i: pooled(y, q['m'], Z1, ion, i), grp)}
        r['descriptive: rho(m, Ecb | Cmax) within-ion pooled'] = T.pooled_partial(Ecb, q['m'], q['Cmax'], ion)
        r['descriptive: rho(m, hop | Cmax) within-ion pooled'] = T.pooled_partial(hop, q['m'], q['Cmax'], ion)
        if 'chem' in t:
            D = pd.get_dummies(t.chem.fillna('NA')).to_numpy(float)[:, 1:]; Z2 = np.column_stack([Z1, D])
            r['M2 (+chem dummies, report only)'] = {'est': pooled(y, q['m'], Z2, ion), '95%': T.boot(lambda i: pooled(y, q['m'], Z2, ion, i), grp)}
        out[nm] = r; print(nm, json.dumps(r, default=float), flush=True)
    ci = [out[k]['M1 partial rho(y, m | Cmax, Ecb, hop)']['95%'] for k in ('UMA-final', 'LiTraj', 'Lit')]
    out['VERDICT M1 robust (>=2 of 3 lo>0, none hi<0)'] = bool(sum(c[0] > 0 for c in ci) >= 2 and not any(c[1] < 0 for c in ci))
    (OUT/'results_51b.json').write_text(json.dumps(out, indent=1, default=float)); print(out['VERDICT M1 robust (>=2 of 3 lo>0, none hi<0)'])


if __name__ == '__main__':
    main()
