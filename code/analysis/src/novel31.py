"""Round 31 (pre-registered: experiments/novel31/protocol.md): more endpoint information on top of I1 —
A1 adiabatic framework, B1 bistable framework, D1 endpoint-displacement compliance.
  experiments/feature_venv/bin/python -W ignore -m src.novel31 features
  experiments/feature_venv/bin/python -W ignore -m src.novel31 screen
  experiments/feature_venv/bin/python -W ignore -m src.novel31 confirm
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc

from .common import ROOT
from .c2_fast import NSLICE
from .neighbour23 import grid
from . import components25 as C25
from . import novel26 as N26
from . import novel27 as N27
from . import novel30 as N30
from . import dx29 as D29

OUT = ROOT/'experiments/novel31'
NO = 81
SP = np.arange(0, 9)/8                      # framework states s' = 0, 1/8, ..., 1
SIGMAS = [0.05, 0.1, 0.2, 0.5]
SEED = 63100
N_ALL = 25


def parts(P, cart, rref, q, cat, qm):
    D = np.maximum(np.linalg.norm(P[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    C2 = np.clip(rref[ok][None] - D[:, ok], 0, None)**2
    return Ec, C2, ok


def terms(cI, cF, el, q, cat, qm, x0, x1, cut):
    pts, _ = grid(x0, x1 - x0); rI = N30.refs2(cI, cF, el, x0, x1, cut)
    E9 = np.empty((len(SP), len(pts)))
    for i, s in enumerate(SP):
        Ec, C2, _ = parts(pts, cI + s*(cF - cI), rI, q, cat, qm); E9[i] = Ec + 0.1*C2.sum(1)
    # D1 on the I1 framework (slice k uses s_k; ends use 0 and 1)
    u = np.linalg.norm(cF - cI, axis=1); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    ED = np.empty((len(SIGMAS), len(pts)))
    blocks = [(0, 1, 0.0), (1, 2, 1.0)] + [(2 + j*NO, 2 + (j + 1)*NO, s) for j, s in enumerate(sl)]
    for a, b, s in blocks:
        Ec, C2, ok = parts(pts[a:b], cI + s*(cF - cI), rI, q, cat, qm)
        for i, sg in enumerate(SIGMAS):
            f = 1/(1 + u[ok]/sg); ED[i, a:b] = Ec + 0.1*(f[None]*C2).sum(1)
    return E9.astype(np.float32), ED.astype(np.float32)


def job(a):
    kind, key, args = a
    try:
        both = {'uma': N30.uma_both, 'litraj': N30.litraj_both, 'lit': N30.lit_both}[kind](*args)
        return (key, terms(*both))
    except Exception as ex:
        return (key, repr(ex))


def features():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    lit = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); ox = json.loads((ROOT/'experiments/em22/oxidation.json').read_text())
    jobs = {'uma': [('uma', f'{r.icsd}|{int(r.path)}|{r.ion}', (r.icsd, int(r.path), r.ion)) for r in d.itertuples()],
            'litraj': [('litraj', e, (e,)) for e in lt.edge_id],
            'lit': [('lit', str(int(j)), (int(j), i, ox[str(int(j))])) for j, i in zip(lit.jid, lit.ion)]}
    for name, args in jobs.items():
        if (OUT/f'terms_{name}.npz').exists(): continue
        with Pool(6) as p: res = p.map(job, args, chunksize=8)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r for r in res if isinstance(r[1], str)]
        np.savez_compressed(OUT/f'terms_{name}.npz', ids=np.array([r[0] for r in ok]), E9=np.stack([r[1][0] for r in ok]), ED=np.stack([r[1][1] for r in ok]))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:3], flush=True)


# ---------------- analysis ----------------
SETS = ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']
mm = N26.minimax


def i1_from_E9(E9):
    """Rebuild I1 from the 9 framework states: ends at s'=0 and 1, slice k at s'=k/8."""
    E = np.empty(E9.shape[::2]); E[:, 0] = E9[:, 0, 0]; E[:, 1] = E9[:, 8, 1]
    for k in range(NSLICE): a = 2 + k*NO; E[:, a:a + NO] = E9[:, k + 1, a:a + NO]
    return E


def attach(S):
    N30.attach(S)
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = np.load(OUT/f'terms_{name}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids'])
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            gi = key.reindex(ids.astype(str).to_numpy()).to_numpy(); assert np.isfinite(gi).all(); gi = gi.astype(int)
            S[s]['E9'] = z['E9'][gi].astype(float); S[s]['ED'] = z['ED'][gi].astype(float)
    for k in SETS:
        s = S[k]; s['I1'] = mm(s['EI1']); s['I1_rebuilt'] = mm(i1_from_E9(s['E9']))


def cand(s, c, w=None):
    if c == 'A1': return mm(s['E9'].min(1))
    if c == 'B1': return mm(np.minimum(s['E9'][:, 0], s['E9'][:, 8]))
    if c == 'D1': return mm(s['ED'][:, SIGMAS.index(w)])
    raise KeyError(c)


def dd(s, a, b, level):
    y, ion, grp = s['y'], s['ion'], s['grp']
    lo, hi = N27.boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(b, y, ion, t), grp, level, SEED)
    return C25.pooled(a, y, ion) - C25.pooled(b, y, ion), lo, hi


def wd(s, a, b):
    y, grp = s['y'], s['grp']; w0, w1 = D29.within(b, y, grp), D29.within(a, y, grp)
    if not np.isfinite(w0): return np.nan, np.nan, np.nan
    lo, hi = N27.boot(lambda t: D29.within(a, y, grp, t) - D29.within(b, y, grp, t), grp, 0.95, SEED)
    return w1 - w0, lo, hi


def screen():
    S = C25.load_sets(); attach(S); dev = S['UMA-dev']; y, ion = dev['y'], dev['ion']
    chk = {k: float(np.nanmax(np.abs(S[k]['I1_rebuilt'] - S[k]['I1']))) for k in SETS}
    sc = {g: C25.pooled(cand(dev, 'D1', g), y, ion) for g in SIGMAS}; gb = max(sc, key=sc.get); rows = []
    for c, w in [('A1', None), ('B1', None), ('D1', gb)]:
        a = cand(dev, c, w); d, lo, hi = dd(dev, a, dev['I1'], 0.95); wv = wd(dev, a, dev['I1'])
        rows.append({'cand': c, 'w': w, 'dev_rho': C25.pooled(a, y, ion), 'I1_dev': C25.pooled(dev['I1'], y, ion), 'd_vs_I1': d, 'lo95': lo, 'hi95': hi,
                     'within_d': wv[0], 'within_lo': wv[1], 'within_hi': wv[2], 'passed': bool(lo > 0 and wv[0] > 0)})
    R = pd.DataFrame(rows).sort_values('d_vs_I1', ascending=False); R.to_csv(OUT/'screen_dev.csv', index=False)
    chosen = []
    for r in R[R.passed].itertuples():
        if any(abs(C25.sp(cand(dev, r.cand, r.w), cand(dev, c, w))) > 0.8 and {r.cand, c} == {'A1', 'B1'} for c, w in chosen): continue
        chosen.append((r.cand, r.w))
    fz = {'check max |I1 rebuilt − round 30|': chk, 'D1 sigma scan': sc, 'chosen': [{'cand': c, 'w': w} for c, w in chosen]}
    (OUT/'frozen.json').write_text(json.dumps(fz, indent=1, default=float))
    pd.set_option('display.width', 250); print(R.round(4).to_string(index=False)); print(json.dumps(fz, indent=1, default=float))


def confirm():
    fz = json.loads((OUT/'frozen.json').read_text()); ch = [(x['cand'], x['w']) for x in fz['chosen']]
    S = C25.load_sets(); attach(S); m = max(len(ch), 1); level = 1 - 0.05/m; rows = []
    allc = ch + [(c, w) for c, w in [('A1', None), ('B1', None), ('D1', 0.1)] if c not in [x for x, _ in ch]]
    for nm in SETS:
        s = S[nm]
        for c, w in allc:
            conf = (c, w) in ch; a = cand(s, c, w); d, lo, hi = dd(s, a, s['I1'], level if conf else 0.95)
            r = {'set': nm, 'variant': c, 'w': w, 'confirmatory': conf, 'rho': C25.pooled(a, s['y'], s['ion']), 'I1': C25.pooled(s['I1'], s['y'], s['ion']),
                 'ESB v1.0': C25.pooled(s['ESB'], s['y'], s['ion']), 'd_vs_I1': d, 'lo': lo, 'hi': hi, 'AUC': C25.macro_auc(a, s['y'], s['ion'])}
            if conf: _, l25, h25 = dd(s, a, s['I1'], 1 - 0.05/N_ALL); r.update(lo_all25=l25, hi_all25=h25)
            r.update(dict(zip(['within_d', 'within_lo', 'within_hi'], wd(s, a, s['I1'])))); rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/'confirm.csv', index=False); verdict = {}
    for c, w in ch:
        tt = R[(R.variant == c) & R.confirmatory & R.set.isin(['UMA-final', 'LiTraj'])]
        verdict[c] = {'w': w, 'both_positive': bool((tt.lo > 0).all()), 'any_negative': bool((tt.hi < 0).any()),
                      'supported': bool((tt.lo > 0).all()), 'supported with all-25 Bonferroni': bool((tt.lo_all25 > 0).all())}
    (OUT/'summary.json').write_text(json.dumps({'level': level, 'verdict': verdict}, indent=1, default=float))
    pd.set_option('display.width', 250); print(json.dumps({'level': level, 'verdict': verdict}, indent=1, default=float)); print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    {'features': features, 'screen': screen, 'confirm': confirm}[sys.argv[1]]()
