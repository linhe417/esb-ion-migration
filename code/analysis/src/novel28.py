"""Round 28 (pre-registered: experiments/novel28/protocol.md): new-mechanism descriptor candidates, development-only screen,
then one confirmation.
  experiments/feature_venv/bin/python -W ignore -m src.novel28 features
  experiments/feature_venv/bin/python -W ignore -m src.novel28 screen
  experiments/feature_venv/bin/python -W ignore -m src.novel28 confirm
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .common import ROOT
from .c2_fast import NSLICE, RADII
from .surrogate_round15 import ANION_R, CUT
from . import litraj20 as L20
from . import em22 as E22
from . import components25 as C25
from . import novel26 as N26
from . import novel27 as N27

OUT = ROOT/'experiments/novel28'
NO = 81
SEED = 62800
TAUS = [0.003, 0.01, 0.03, 0.1, 0.3]
W_P = N27.W_P
R_MOB = {'Li': 0.76, 'Na': 1.02, 'K': 1.38, 'Mg': 0.72}
XP = json.loads((OUT/'pauling_X_pymatgen.json').read_text())
SCAL = ['T2', 'T4', 'T5', 'T12', 'T15']
LABEL = {'T1': 'T1 thermal window (soft-min)', 'T2': 'T2 end-site distortion', 'T4': 'T4 local carrier density',
         'T5': 'T5 local covalency ΔX', 'T12': 'T12 framework stiffness density', 'T15': 'T15 site looseness'}
N_ALL = 20


def scalars(pts, cart, el, rref, q, cat, qm, mob, x0, x1, cut):
    an = np.array([x in ANION_R for x in el]); mid = 0.5*(x0 + x1)
    cu = np.array([cut.get(x, np.nan) for x in el], dtype=float)
    dist, loose, dis = [], [], []
    for x in (x0, x1):
        d = np.linalg.norm(cart - x, axis=1); m = an & np.isfinite(cu) & (d <= cu); dist.append(m); dd = d[m]
        if m.any(): loose.append(float(np.mean(dd - (R_MOB[mob] + np.array([ANION_R[e] for e in el[m]])))))
        dis.append(float(np.mean(((dd - dd.mean())/dd.mean())**2)) if len(dd) >= 2 else 0.0)
    T2 = float(np.mean(dis)); T15 = float(np.mean(loose)) if loose else np.nan
    dm = np.linalg.norm(cart - mid, axis=1)
    T4 = float(((el == mob) & (dm <= 6.0)).sum()/(4/3*np.pi*6.0**3))
    anion_end = dist[0] | dist[1]; fc = cat & (el != mob) & (dm <= 4.0)
    xa = [XP.get(e) for e in el[anion_end]]; xc = [XP.get(e) for e in el[fc]]
    xa = [v for v in xa if v is not None]; xc = [v for v in xc if v is not None]
    T5 = float(np.mean(xa) - np.mean(xc)) if xa and xc else np.nan
    ai = np.where(an & (dm <= 5.0))[0]; ci = np.where(cat & (el != mob))[0]; vals = []
    for a in ai:
        r = np.linalg.norm(cart[ci] - cart[a], axis=1); r = r[r > 1e-6]
        if not len(r): continue
        rr = np.linalg.norm(cart[ci] - cart[a], axis=1); ok = (rr > 1e-6) & (rr <= 1.3*r.min())
        vals.append(float((np.abs(q[a]*q[ci][ok])/rr[ok]**3).sum()))
    T12 = float(np.mean(vals)) if vals else np.nan
    return [T2, T4, T5, T12, T15]


def job(a):
    kind, key, args, cutd = a
    try:
        g = {'uma': N26.uma_geom, 'litraj': N26.litraj_geom, 'lit': N26.lit_geom}[kind](*args)
        return (key, scalars(*g, cutd))
    except Exception as ex:
        return (key, repr(ex))


def features():
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    lit = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); ox = json.loads((ROOT/'experiments/em22/oxidation.json').read_text())
    jobs = {'uma': [('uma', f'{r.icsd}|{int(r.path)}|{r.ion}', (r.icsd, int(r.path), r.ion), CUT[r.ion]) for r in d.itertuples()],
            'litraj': [('litraj', e, (e,), L20.CUT) for e in lt.edge_id],
            'lit': [('lit', str(int(j)), (int(j), i, ox[str(int(j))]), E22.CUT[i]) for j, i in zip(lit.jid, lit.ion)]}
    for name, args in jobs.items():
        if (OUT/f'scalars_{name}.csv').exists(): continue
        with Pool(6) as p: res = p.map(job, args, chunksize=16)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r for r in res if isinstance(r[1], str)]
        pd.DataFrame([[r[0], *r[1]] for r in ok], columns=['id'] + SCAL).to_csv(OUT/f'scalars_{name}.csv', index=False)
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:2], flush=True)


# ---------------- analysis ----------------
def area_w():
    a = [np.pi*0.075**2] + [2*np.pi*r*0.15/8 for r in RADII for _ in range(8)]
    return np.array(a)


def thermal(E, tau):
    g = E[:, 2:].reshape(len(E), NSLICE, NO); a = area_w(); m = g.min(2, keepdims=True)
    F = m[..., 0] - tau*np.log((a[None, None]*np.exp(-(g - m)/tau)).sum(2)/a.sum())
    return F.max(1) - 0.5*(E[:, 0] + E[:, 1])


def attach(S):
    N26.attach(S)
    for k in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']:
        s = S[k]; E = s['Ec_n'] + 0.1*s['Es_n']; s['E'] = E; s['ESB'] = N26.minimax(E)
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = pd.read_csv(OUT/f'scalars_{name}.csv', dtype={'id': str}).set_index('id')
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            zz = z.reindex(ids.astype(str).to_numpy()); assert zz.index.notna().all() and len(zz) == len(t)
            for c in SCAL: S[s][c] = zz[c].to_numpy(float)


def score(s, c, w):
    if c == 'T1': return thermal(s['E'], w)
    return N27.zs(s['ESB'], s['ion']) + w*np.nan_to_num(N27.zs(s[c], s['ion']), nan=0.0)   # deviation D1: missing feature -> neutral


def alone(s, c):
    return thermal(s['E'], 0.03) if c == 'T1' else s[c]


def diff(s, a, b, level):
    y, ion, grp = s['y'], s['ion'], s['grp']
    lo, hi = N27.boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(b, y, ion, t), grp, level, SEED)
    return C25.pooled(a, y, ion) - C25.pooled(b, y, ion), lo, hi


def screen():
    S = C25.load_sets(); attach(S); dev = S['UMA-dev']; y, ion = dev['y'], dev['ion']; b0 = C25.pooled(dev['ESB'], y, ion); rows = []
    for c in ['T1'] + SCAL:
        ws = TAUS if c == 'T1' else W_P
        sc = {w: C25.pooled(score(dev, c, w), y, ion) for w in ws}; w = max(sc, key=sc.get)
        d, lo, hi = diff(dev, score(dev, c, w), dev['ESB'], 0.95)
        rows.append({'cand': c, 'label': LABEL[c], 'w': w, 'dev_rho': sc[w], 'd': d, 'lo95': lo, 'hi95': hi, 'passed': lo > 0,
                     'alone_rho': C25.pooled(alone(dev, c), y, ion), 'n_finite': int(np.isfinite(alone(dev, c)).sum()),
                     'scan': json.dumps({str(k): round(v, 4) for k, v in sc.items()})})
    R = pd.DataFrame(rows).sort_values('d', ascending=False); R.to_csv(OUT/'screen_dev.csv', index=False)
    chosen = []
    for r in R[R.passed].itertuples():
        if any(abs(C25.sp(alone(dev, r.cand), alone(dev, c))) > 0.8 for c, _ in chosen): continue
        chosen.append((r.cand, r.w))
        if len(chosen) == 3: break
    fz = {'ESB v1.0 dev rho': b0, 'chosen': [{'cand': c, 'label': LABEL[c], 'w': w} for c, w in chosen]}
    (OUT/'frozen.json').write_text(json.dumps(fz, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    print('ESB v1.0 dev', round(b0, 4)); print(R.drop(columns='label').round(4).to_string(index=False)); print(json.dumps(fz, indent=1, default=float, ensure_ascii=False))


def confirm():
    fz = json.loads((OUT/'frozen.json').read_text()); ch = [(x['cand'], x['w']) for x in fz['chosen']]
    S = C25.load_sets(); attach(S); m = max(len(ch), 1); level = 1 - 0.05/m; rows = []
    for nm in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']:
        s = S[nm]
        for c, w in ch:
            a = score(s, c, w); d, lo, hi = diff(s, a, s['ESB'], level); _, lo20, hi20 = diff(s, a, s['ESB'], 1 - 0.05/N_ALL)
            rows.append({'set': nm, 'variant': LABEL[c], 'w': w, 'rho': C25.pooled(a, s['y'], s['ion']), 'ESB v1.0': C25.pooled(s['ESB'], s['y'], s['ion']),
                         'd': d, 'lo': lo, 'hi': hi, 'lo_all20': lo20, 'hi_all20': hi20, 'AUC': C25.macro_auc(a, s['y'], s['ion'])})
    R = pd.DataFrame(rows); R.to_csv(OUT/'confirm.csv', index=False); verdict = {}
    for c, w in ch:
        tt = R[(R.variant == LABEL[c]) & R.set.isin(['UMA-final', 'LiTraj', 'Lit'])]
        verdict[LABEL[c]] = {'w': w, 'n_pos': int((tt.lo > 0).sum()), 'n_neg': int((tt.hi < 0).sum()),
                             'supported': bool((tt.lo > 0).sum() >= 2 and (tt.hi < 0).sum() == 0),
                             'supported with all-20 Bonferroni': bool((tt.lo_all20 > 0).sum() >= 2 and (tt.hi_all20 < 0).sum() == 0)}
    scr = pd.read_csv(OUT/'screen_dev.csv'); allr = []
    for r in scr.itertuples():
        for nm in ['UMA-final', 'LiTraj', 'Lit']:
            s = S[nm]; d, lo, hi = diff(s, score(s, r.cand, r.w), s['ESB'], 0.95)
            allr.append({'cand': r.cand, 'set': nm, 'w': r.w, 'd': d, 'lo95': lo, 'hi95': hi, 'alone_rho': C25.pooled(alone(s, r.cand), s['y'], s['ion'])})
    pd.DataFrame(allr).to_csv(OUT/'all_candidates_test_descriptive.csv', index=False)
    summ = {'level': level, 'verdict': verdict}; (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(json.dumps(summ, indent=1, default=float, ensure_ascii=False)); print(R.round(4).to_string(index=False)); print(pd.DataFrame(allr).round(3).to_string(index=False))


if __name__ == '__main__':
    {'features': features, 'screen': screen, 'confirm': confirm}[sys.argv[1]]()
