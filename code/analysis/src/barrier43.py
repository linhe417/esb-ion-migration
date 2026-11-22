"""Round 43: barrier vs prefactor in experimental log sigma; does ESB track measured Ea? (experiments/barrier43/protocol.md)
  experiments/dd_venv/bin/python -I -W ignore src/barrier43.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/barrier43'; KB = 8.617333e-5; NB = 2000; SEED = 65430


def decomp(d):
    x = -d.Ea/(KB*d.TK*np.log(10)); a = d.logsig - x; v = d.logsig.var()
    return {'var(x_E)': x.var()/v, 'var(logA)': a.var()/v, '2cov': 2*np.cov(x, a)[0, 1]/v}, x, a


def r2(d, within=False):
    if within:
        d = d[d.groupby('group').logsig.transform('size') >= 2]
        y = d.logsig - d.groupby('group').logsig.transform('mean'); e = d.Ea - d.groupby('group').Ea.transform('mean')
    else: y, e = d.logsig, d.Ea
    return float(np.corrcoef(y, e)[0, 1]**2) if len(d) > 3 else np.nan, int(len(d))


def boot(d, f):
    u = d.group.unique(); idx = {k: np.where(d.group.to_numpy() == k)[0] for k in u}; rng = np.random.default_rng(SEED); v = []
    for _ in range(NB):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); v.append(f(d.iloc[i]))
    v = np.array(v, float); v = v[np.isfinite(v)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def cls(r): return 'barrier-dominant' if r >= 0.6 else ('mixed' if r >= 0.3 else 'prefactor-dominant')


def main():
    C = pd.read_csv(ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv'); C['name'] = C['name'].astype(str)
    D = pd.DataFrame({'name': C.name, 'logsig': C.log_target, 'Ea': C['Arrhenius Barrier (eV)'], 'TK': C.temperature + 273.15, 'group': C.leakage_group_id})
    D = D[D.logsig.notna() & D.Ea.notna()].reset_index(drop=True); out = {'Q1 n records': len(D), 'Q1 n families': int(D.group.nunique())}
    dc, x, a = decomp(D); out['Q1 variance fractions of log sigma'] = dc
    b = float(np.polyfit(D.Ea, a, 1)[0]); out['Q1 Meyer-Neldel slope b (logA per eV)'] = b; out['Q1 T_MN (K)'] = float(1/(KB*np.log(10)*b)) if b > 0 else None
    out['Q1 MN slope 95%'] = boot(D, lambda d: np.polyfit(d.Ea, decomp(d)[2], 1)[0])
    for w in (False, True):
        k = 'within-family' if w else 'cross-family'; r, n = r2(D, w)
        out[f'Q1 R2_E {k}'] = {'R2': r, 'n': n, '95%': boot(D, lambda d: r2(d, w)[0]), 'class': cls(r)}
    # Q2
    M = pd.DataFrame(json.loads((ROOT/'experiments/usm_md34/manifest.json').read_text()))
    bv = json.loads((ROOT/'experiments/usm_md34/bvse_formal.json').read_text())
    M['BVSE'] = pd.to_numeric(pd.Series([bv.get(m, {}).get('E_3D') for m in M.mid]), errors='coerce'); M['ESB'] = pd.to_numeric(M.ESB_3D, errors='coerce')
    M = M.merge(pd.read_csv(ROOT/'experiments/audit_lili.csv')[['mid', 'min_LiLi']], on='mid')
    Q = M.merge(D[['name', 'Ea', 'TK']].drop_duplicates('name'), on='name'); Q = Q[np.isfinite(Q.ESB) & Q.Ea.notna()].copy()
    Q['logA'] = Q.logsig + Q.Ea/(KB*Q['TK']*np.log(10))
    sp = lambda d, a, b: float(spearmanr(d[a], d[b])[0]) if len(d) > 3 else np.nan
    for name, d in (('all', Q), ('no clash', Q[Q.min_LiLi >= 2.0]), ('clash', Q[Q.min_LiLi < 2.0])):
        dB = d[d.BVSE.notna()]
        out[f'Q2 {name}'] = {'n': len(d), 'rho(ESB, Ea)': sp(d, 'ESB', 'Ea'), 'rho(ESB, Ea) 95%': boot(d, lambda z: sp(z, 'ESB', 'Ea')),
                             'rho(-ESB, logsig)': -sp(d, 'ESB', 'logsig'), 'rho(BVSE, Ea)': sp(dB, 'BVSE', 'Ea'), 'rho(-BVSE, logsig)': -sp(dB, 'BVSE', 'logsig'),
                             'rho(Ea, logsig)': sp(d, 'Ea', 'logsig'), 'rho(ESB, logA)': sp(d, 'ESB', 'logA')}
    nc = Q[Q.min_LiLi >= 2.0]; o = out['Q2 no clash']
    o['PASS ESB experimental-barrier descriptor'] = bool(o['rho(ESB, Ea)'] >= 0.30 and o['rho(ESB, Ea) 95%'][0] > 0 and o['rho(ESB, Ea)'] > o['rho(BVSE, Ea)'])
    def pres(a, b, c):
        a, b, c = rankdata(a), rankdata(b), rankdata(c); X = np.column_stack([np.ones(len(c)), c]); R = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        return float(np.corrcoef(R(a), R(b))[0, 1])
    o['partial rho(-ESB, logsig | Ea)'] = pres(-nc.ESB, nc.logsig, nc.Ea)
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); Q.to_csv(OUT/'q2_table.csv', index=False)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
