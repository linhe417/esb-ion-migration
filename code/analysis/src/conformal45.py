"""Round 45: conformal prediction intervals and conformal selection on top of ESB (pre-registered: experiments/conformal45/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/conformal45.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/conformal45'; ALPHA = 0.1; C = 0.5


def qhat(s, a=ALPHA):
    s = np.sort(np.asarray(s, float)); n = len(s); k = int(np.ceil((n + 1)*(1 - a)))
    return float(s[min(k, n) - 1]) if k <= n else np.inf


class M0:
    def fit(self, d): self.m = d.y.mean(); return self
    def band(self, d): return np.full(len(d), self.m), np.full(len(d), self.m)


class M1:
    def __init__(self, x='x'): self.x = x
    def fit(self, d): self.f = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(d[self.x], d.y); return self
    def pred(self, d): return self.f.predict(d[self.x])
    def band(self, d): p = self.pred(d); return p, p


class M2:
    def __init__(self, x='x'): self.x = x
    def fit(self, d):
        X = d[[self.x, 'hop']].to_numpy(); kw = dict(loss='quantile', n_estimators=200, max_depth=3, random_state=0)
        self.lo = GradientBoostingRegressor(alpha=ALPHA/2, **kw).fit(X, d.y); self.hi = GradientBoostingRegressor(alpha=1 - ALPHA/2, **kw).fit(X, d.y); return self
    def band(self, d): X = d[[self.x, 'hop']].to_numpy(); return self.lo.predict(X), self.hi.predict(X)


def calibrate(m, cal):
    lo, hi = m.band(cal); return qhat(np.maximum(lo - cal.y, cal.y - hi))


def evaluate(m, Q, te, nb=2000, seed=65451):
    lo, hi = m.band(te); L, H = lo - Q, hi + Q; cov = ((te.y >= L) & (te.y <= H)).to_numpy()
    g = te.grp.to_numpy(); u = np.unique(g); idx = {k: np.where(g == k)[0] for k in u}; rng = np.random.default_rng(seed)
    bs = [cov[np.concatenate([idx[k] for k in rng.choice(u, len(u))])].mean() for _ in range(nb)]
    return {'n': int(len(te)), 'coverage': float(cov.mean()), 'coverage 95%': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            'median width eV': float(np.median(H - L))}


def select(m, cal, te, q):
    sc, st = m.pred(cal), m.pred(te); null = (cal.y >= C).to_numpy(); n = len(cal)
    p = np.array([(1 + np.sum(null & (sc <= s)))/(n + 1) for s in st]); o = np.argsort(p); m_ = len(p)
    ok = np.where(p[o] <= q*np.arange(1, m_ + 1)/m_)[0]; sel = np.zeros(m_, bool)
    if len(ok): sel[o[:ok.max() + 1]] = True
    true = (te.y < C).to_numpy(); ns = int(sel.sum())
    return {'q': q, 'n selected': ns, 'selected fraction': ns/m_, 'FDR': float((sel & ~true).sum()/max(ns, 1)),
            'power': float((sel & true).sum()/max(true.sum(), 1)), 'base rate (y<0.5)': float(true.mean())}


def load():
    L = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    L = pd.DataFrame({'grp': L.material_id, 'y': L.em_dft, 'x': L.ESB, 'bvse': L.em_bvse, 'hop': L.hop_A, 'split': L._split})
    a = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    f = pd.read_csv(ROOT/'experiments/esb_ablation/features.csv', dtype={'icsd': str})
    U = a[['icsd', 'path', 'ion', 'E_KRA', 'hop_A', 'split']].merge(f[['icsd', 'path', 'ion', 'full']], on=['icsd', 'path', 'ion'])
    U = pd.DataFrame({'grp': U.icsd, 'ion': U.ion, 'y': U.E_KRA, 'x': U.full, 'hop': U.hop_A, 'split': U.split})
    rng = np.random.default_rng(65450); U['part'] = U.split
    for ion in U.ion.unique():
        s = sorted(U[(U.ion == ion) & (U.split == 'dev')].grp.unique()); cal = set(rng.choice(s, len(s)//2, replace=False))
        U.loc[(U.ion == ion) & (U.split == 'dev'), 'part'] = ['cal' if g in cal else 'fit' for g in U[(U.ion == ion) & (U.split == 'dev')].grp]
    E = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); E = pd.DataFrame({'grp': E.pristine_formula, 'ion': E.ion, 'y': E.target, 'x': E.ESB, 'hop': E.hop_A})
    fin = lambda d: d[np.isfinite(d.x) & np.isfinite(d.y) & np.isfinite(d.hop)].reset_index(drop=True)
    return fin(L), fin(U), fin(E)


def main():
    L, U, E = load(); out = {'n': {'LiTraj': len(L), 'UMA': len(U), 'Devi': len(E)}}; E1 = {}; E3 = {}
    sets = {'LiTraj': (L[L.split == 'train'], L[L.split == 'val'], L[L.split == 'test'])}
    for ion in ('Li', 'Na', 'K', 'Mg'):
        d = U[U.ion == ion]; sets[f'UMA-{ion}'] = (d[d.part == 'fit'], d[d.part == 'cal'], d[d.part == 'final'])
    for name, (fi, ca, te) in sets.items():
        r = {}
        for mn, m in (('M0 constant', M0()), ('M1 isotonic(ESB)', M1()), ('M2 CQR(ESB, hop)', M2())):
            m.fit(fi); r[mn] = evaluate(m, calibrate(m, ca), te)
        if name == 'LiTraj':
            for mn, m in (('M1 isotonic(BVSE-NEB)', M1('bvse')), ('M2 CQR(BVSE-NEB, hop)', M2('bvse'))):
                m.fit(fi); r[mn] = evaluate(m, calibrate(m, ca), te)
        E1[name] = r; m = M1().fit(fi); E3[name] = [select(m, ca, te, q) for q in (0.1, 0.2)]
        if name == 'LiTraj': mb = M1('bvse').fit(fi); E3['LiTraj (BVSE-NEB score)'] = [select(mb, ca, te, q) for q in (0.1, 0.2)]
    out['E1'] = E1; out['E3'] = E3
    # E2 shift: UMA-Li -> LiTraj test, Devi-Li
    fi, ca, _ = sets['UMA-Li']; te, va = L[L.split == 'test'], L[L.split == 'val']; E2 = {}
    for mn, m in (('M1', M1()), ('M2', M2())):
        m.fit(fi); Q = calibrate(m, ca); r = {'no recal, LiTraj test': evaluate(m, Q, te), 'no recal, Devi-Li': evaluate(m, Q, E[E.ion == 'Li'])}
        rng = np.random.default_rng(65452)
        for k in (25, 50, 100):
            cv = []
            for _ in range(200):
                Qk = calibrate(m, va.iloc[rng.choice(len(va), k, replace=False)]); lo, hi = m.band(te); cv.append(float(((te.y >= lo - Qk) & (te.y <= hi + Qk)).mean()))
            r[f'recal k={k} on LiTraj val'] = {'mean coverage': float(np.mean(cv)), '5th pct coverage': float(np.percentile(cv, 5))}
        E2[mn] = r
    out['E2'] = E2
    cov_ok = all(0.86 <= v[k]['coverage'] <= 0.94 for v in E1.values() for k in ('M1 isotonic(ESB)', 'M2 CQR(ESB, hop)'))
    inf = {s: min(E1[s]['M1 isotonic(ESB)']['median width eV'], E1[s]['M2 CQR(ESB, hop)']['median width eV'])/E1[s]['M0 constant']['median width eV'] for s in E1}
    s4 = {s: (E3[s][1]['FDR'] <= 0.25 and E3[s][1]['power'] >= 0.20) for s in ('LiTraj', 'UMA-Li')}
    out['S1 validity (all ESB models in [0.86,0.94])'] = bool(cov_ok); out['width ratio best ESB / M0'] = inf
    out['S2 informative (LiTraj & UMA-Li <= 0.80)'] = bool(inf['LiTraj'] <= 0.80 and inf['UMA-Li'] <= 0.80); out['S4 selection'] = s4
    out['WORTH A PAPER (S1 & S2 & S4)'] = bool(out['S1 validity (all ESB models in [0.86,0.94])'] and out['S2 informative (LiTraj & UMA-Li <= 0.80)'] and all(s4.values()))
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'results.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
