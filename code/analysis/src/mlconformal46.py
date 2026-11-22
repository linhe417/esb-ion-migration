"""Round 46: ML + conformal interval prediction for migration barriers (pre-registered: experiments/mlconformal46/protocol.md)."""
import json, sys, os
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import conformal45 as K

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/mlconformal46'; KW = dict(max_iter=300, learning_rate=0.05, max_depth=3, random_state=0)


class MLS:
    def __init__(s, F): s.F = F
    def fit(s, d): s.m = HGB(loss='squared_error', **KW).fit(d[s.F], d.y); return s
    def pred(s, d): return s.m.predict(d[s.F])
    def band(s, d): p = s.pred(d); return p, p


class MLQ:
    def __init__(s, F): s.F = F
    def fit(s, d):
        s.lo = HGB(loss='quantile', quantile=K.ALPHA/2, **KW).fit(d[s.F], d.y); s.hi = HGB(loss='quantile', quantile=1 - K.ALPHA/2, **KW).fit(d[s.F], d.y); return s
    def band(s, d): return s.lo.predict(d[s.F]), s.hi.predict(d[s.F])


def decided(m, Q, te):
    lo, hi = m.band(te); L, H = lo - Q, hi + Q; below, above = H < K.C, L > K.C; dec = below | above
    corr = (below & (te.y < K.C)) | (above & (te.y >= K.C))
    return {'decided fraction': float(dec.mean()), 'accuracy of decided': float(corr[dec].mean()) if dec.any() else None,
            'n decided fast (<0.5)': int(below.sum()), 'n decided slow': int(above.sum())}


def run(fi, ca, te, F, tag, extra=None):
    r = {}
    models = [('M0 constant', K.M0()), ('ESB-only M2 CQR(ESB, hop)', K.M2()), ('ML-S', MLS(F)), ('ML-CQR', MLQ(F))] + (extra or [])
    for mn, m in models:
        m.fit(fi); Q = K.calibrate(m, ca); r[mn] = K.evaluate(m, Q, te, seed=65461); r[mn].update(decided(m, Q, te))
    ms = MLS(F).fit(fi); r['selection ML-S'] = [K.select(ms, ca, te, q) for q in (0.1, 0.2)]
    return r


def main():
    L, U, _ = K.load(); out = {}
    Lr = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    Lr = Lr[np.isfinite(Lr.ESB) & np.isfinite(Lr.em_dft) & np.isfinite(Lr.hop_A)].reset_index(drop=True)
    assert len(Lr) == len(L)
    for c in ('ESB_steric_only', 'ESB_elec_only', 'combo', 'dd_at_ESB_TS'): L[c] = Lr[c].to_numpy()
    L['TM'] = Lr.has_specific_TM.astype(int).to_numpy()
    for c in sorted(Lr.chem.unique()): L[f'chem_{c}'] = (Lr.chem == c).astype(int).to_numpy()
    el = Lr.chemsys.str.split('-'); tr = (L.split == 'train').to_numpy(); cnt = pd.Series([e for i, s in enumerate(el) if tr[i] for e in s]).value_counts()
    els = [e for e, n in cnt.items() if n >= 10 and e != 'Li']
    for e in els: L[f'el_{e}'] = [int(e in s) for s in el]
    FL = ['x', 'ESB_steric_only', 'ESB_elec_only', 'combo', 'dd_at_ESB_TS', 'hop', 'TM'] + [c for c in L if c.startswith('chem_') or c.startswith('el_')]
    fi, ca, te = L[L.split == 'train'], L[L.split == 'val'], L[L.split == 'test']
    out['LiTraj'] = run(fi, ca, te, FL, 'LiTraj', extra=[('ML-S +BVSE', MLS(FL + ['bvse'])), ('ML-CQR +BVSE', MLQ(FL + ['bvse']))])
    ms = MLS(FL + ['bvse']).fit(fi); out['LiTraj']['selection ML-S +BVSE'] = [K.select(ms, ca, te, q) for q in (0.1, 0.2)]
    out['LiTraj features'] = {'n': len(FL), 'elements': els}
    # UMA: random structure split 60/20/20 over all paths
    a = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str}); f = pd.read_csv(ROOT/'experiments/esb_ablation/features.csv', dtype={'icsd': str})
    D = a[['icsd', 'path', 'ion', 'E_KRA', 'hop_A', 'dd_free', 'dd_lin', 'Ec_lin_r2_withmob']].merge(f, on=['icsd', 'path', 'ion'])
    D = D.rename(columns={'icsd': 'grp', 'E_KRA': 'y', 'full': 'x', 'hop_A': 'hop'})
    for i in ('Li', 'Na', 'K', 'Mg'): D[f'ion_{i}'] = (D.ion == i).astype(int)
    rng = np.random.default_rng(65460); g = rng.permutation(sorted(D.grp.unique())); n = len(g)
    part = {k: ('fit' if j < 0.6*n else ('cal' if j < 0.8*n else 'test')) for j, k in enumerate(g)}; D['part'] = D.grp.map(part)
    FU = ['x', 'elec_only', 'steric_only', 'straight_path', 'nearest_cation', 'unit_charge', 'no_mobile_in_elec', 'hop', 'dd_lin', 'Ec_lin_r2_withmob', 'dd_free',
          'ion_Li', 'ion_Na', 'ion_K', 'ion_Mg']
    fi, ca, te = D[D.part == 'fit'], D[D.part == 'cal'], D[D.part == 'test']; out['UMA pooled'] = run(fi, ca, te, FU, 'UMA')
    models = {'M0 constant': K.M0().fit(fi), 'ESB-only M2 CQR(ESB, hop)': K.M2().fit(fi), 'ML-S': MLS(FU).fit(fi), 'ML-CQR': MLQ(FU).fit(fi)}
    Qs = {k: K.calibrate(m, ca) for k, m in models.items()}
    for ion in ('Li', 'Na', 'K', 'Mg'):
        t = te[te.ion == ion]; r = {}
        for k, m in models.items(): r[k] = K.evaluate(m, Qs[k], t, seed=65461); r[k].update(decided(m, Qs[k], t))
        r['selection ML-S'] = [K.select(models['ML-S'], ca[ca.ion == ion], t, q) for q in (0.1, 0.2)]
        out[f'UMA-{ion}'] = r
    ML = ('ML-S', 'ML-CQR'); chk = [out['LiTraj'], out['UMA pooled']] + [out[f'UMA-{i}'] for i in ('Li', 'Na', 'K', 'Mg') if out[f'UMA-{i}']['ML-S']['n'] >= 100]
    out['S1 validity'] = bool(all(0.86 <= c[m]['coverage'] <= 0.94 for c in chk for m in ML))
    ratio = {s: min(out[s][m]['median width eV'] for m in ML)/out[s]['ESB-only M2 CQR(ESB, hop)']['median width eV'] for s in ('LiTraj', 'UMA-Li')}
    out['width ratio best ML / ESB-only'] = ratio; out["S2' narrower (<=0.85)"] = bool(all(v <= 0.85 for v in ratio.values()))
    s4 = {s: (out[s]['selection ML-S'][1]['FDR'] <= 0.25 and out[s]['selection ML-S'][1]['power'] >= 0.20) for s in ('LiTraj', 'UMA-Li')}
    out['S4 selection'] = s4; out['WORTH A PAPER'] = bool(out['S1 validity'] and out["S2' narrower (<=0.85)"] and all(s4.values()))
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
