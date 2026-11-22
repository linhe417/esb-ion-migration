"""Round 30 (pre-registered: experiments/novel30/protocol.md): interpolated-framework ESB (I1) and linear-response relaxation (L1).
  experiments/feature_venv/bin/python -W ignore -m src.novel30 features
  experiments/feature_venv/bin/python -W ignore -m src.novel30 screen
  experiments/feature_venv/bin/python -W ignore -m src.novel30 confirm
"""
import json
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc

from .common import ROOT
from .c2_fast import NSLICE
from .uma_neb_inventory import read_poscar
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from .neighbour23 import SH, refs, grid, UMA_ZIP
from . import litraj20 as L20
from . import em22 as E22
from . import components25 as C25
from . import novel26 as N26
from . import novel27 as N27
from . import dx29 as D29

OUT = ROOT/'experiments/novel30'
NO = 81
KAPPAS = [0.3, 1.0, 3.0, 10.0, 30.0]
SEED = 63000
N_ALL = 22


def ec_es(P, cart, rref, q, cat, qm):
    D = np.maximum(np.linalg.norm(P[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    Es = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
    return Ec + 0.1*Es


def refs2(cI, cF, el, x0, x1, cut):
    d0 = np.linalg.norm(cI - x0, axis=1); d1 = np.linalg.norm(cF - x1, axis=1); rref = np.full(len(el), np.nan)
    for e in set(el):
        c = cut.get(e)
        if c is None or not np.isfinite(c): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
        if len(v): rref[m] = v.mean()
    return rref


def interp_terms(cI, cF, el, q, cat, qm, x0, x1, cut):
    pts, _ = grid(x0, x1 - x0); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    rI = refs2(cI, cF, el, x0, x1, cut)
    E = np.empty(len(pts))
    E[0] = ec_es(pts[:1], cI, rI, q, cat, qm)[0]; E[1] = ec_es(pts[1:2], cF, rI, q, cat, qm)[0]
    for j, s in enumerate(sl):
        a = 2 + j*NO; E[a:a + NO] = ec_es(pts[a:a + NO], cI + s*(cF - cI), rI, q, cat, qm)
    EIS = ec_es(pts, cI, refs(cI, el, x0, x1, cut), q, cat, qm)
    EFS = ec_es(pts, cF, refs(cF, el, x0, x1, cut), q, cat, qm)
    return E, EIS, EFS


def l1_terms(pts, cart, el, rref, q, cat, qm, mob, x0, x1):
    """Linear-response relaxation energies on the v1.0 framework, one array per kappa."""
    mid = 0.5*(x0 + x1); L = np.linalg.norm(x1 - x0)
    J = np.where(np.linalg.norm(cart - mid, axis=1) <= 0.5*L + 1.5 + 4.0)[0]
    allowed = el != mob; R = cart[allowed]; qa = q[allowed]
    V = R[None] - cart[J][:, None]; r = np.linalg.norm(V, axis=-1); r = np.where(r < 1e-6, np.inf, r)
    nn = r.min(1, keepdims=True); sel = r <= 1.3*nn
    w = np.where(sel, np.abs(q[J][:, None]*qa[None])/r**3, 0.0); e = V/np.where(np.isfinite(r), r, 1.0)[..., None]
    M = np.einsum('ak,aki,akj->aij', w, e, e)
    Xv = cart[J][None] - pts[:, None]; D = np.maximum(np.linalg.norm(Xv, axis=-1), 1e-3); n = Xv/D[..., None]
    K = np.einsum('pai,aij,paj->pa', n, M, n)
    qj = q[J]; isc = cat[J]; d = rref[J]
    u = np.where(isc[None], qm*qj[None]*erfc(D/1.5)/D, 0.0)
    du = np.where(isc[None], qm*qj[None]*(-erfc(D/1.5)/D**2 - 2/(np.sqrt(np.pi)*1.5)*np.exp(-(D/1.5)**2)/D), 0.0)
    c = np.where(np.isfinite(d)[None], np.clip(d[None] - D, 0, None), 0.0)
    u = u + 0.1*c**2; du = du - 0.2*c
    f2 = du**2; rigid = (qj == 0)[None]
    out = []
    for k in KAPPAS:
        rel = np.where(K > 0, 0.5*f2/np.where(K > 0, k*K, 1.0), np.inf)
        dE = -np.minimum(rel, np.clip(u, 0, None)); dE = np.where(rigid, 0.0, dE)
        out.append(dE.sum(1))
    return np.array(out)


def uma_both(icsd, path, ion):
    z = zipfile.ZipFile(UMA_ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; L = np.linalg.norm(x1 - x0); keep = np.arange(len(sp)) != k
    cI = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; cF = (((f0[keep] + df[keep])[None] + SH[:, None]).reshape(-1, 3)) @ lat
    el = np.tile(sp[keep], len(SH)); near = np.linalg.norm(cI - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5
    cI, cF, el = cI[near], cF[near], el[near]
    ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
    return cI, cF, el, q, cat, Q_ION[ion], x0, x1, CUT[ion]


def litraj_both(edge):
    z = zipfile.ZipFile(L20.ZIP)
    init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode()); rel = L20.read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
    lat = init[0][0]; k, _, _ = L20.mover(init); sp = rel[0][1]; assert (sp == init[0][1]).all()
    p0 = rel[0][2]; d = (rel[-1][2] - p0) @ np.linalg.inv(lat); d -= np.round(d); p1 = p0 + d @ lat
    x0, x1 = p0[k], p1[k]; L = float(np.linalg.norm(x1 - x0)); mid = 0.5*(x0 + x1); keep = np.arange(len(sp)) != k
    cI, nimg = L20.cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); cF, _ = L20.cloud(lat, p1[keep], 0.5*L + 1.5 + 6.5 + 1.0)
    el = np.tile(sp[keep], nimg); near = np.linalg.norm(cI - mid, axis=1) <= 0.5*L + 1.5 + 6.5
    cI, cF, el = cI[near], cF[near], el[near]
    ox = L20.OXI[edge]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in L20.ANIONS for e in el])
    return cI, cF, el, q, cat, 1.0, x0, x1, L20.CUT


def lit_both(jid, ion, ox):
    e = E22.entry(jid); L, f0, el = E22.frac_of(e['structure_ini']); f1 = E22.frac_of(e['structure_fin'])[1]
    df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
    x0 = f0[k] @ L; x1 = x0 + df[k] @ L; Lh = float(np.linalg.norm(x1 - x0)); mid = 0.5*(x0 + x1); keep = np.arange(len(el)) != k
    cI, nimg = E22.cloud(L, f0[keep] @ L, 0.5*Lh + 1.5 + 6.5 + 1.0); cF, _ = E22.cloud(L, (f0[keep] + df[keep]) @ L, 0.5*Lh + 1.5 + 6.5 + 1.0)
    els = np.tile(el[keep], nimg); near = np.linalg.norm(cI - mid, axis=1) <= 0.5*Lh + 1.5 + 6.5
    cI, cF, els = cI[near], cF[near], els[near]
    q = np.array([ox.get(x, 0.0) for x in els]); cat = np.array([x not in E22.ANIONS for x in els])
    return cI, cF, els, q, cat, E22.QM[ion], x0, x1, E22.CUT[ion]


def job(a):
    kind, key, args = a
    try:
        both = {'uma': uma_both, 'litraj': litraj_both, 'lit': lit_both}[kind](*args)
        EI1, EIS, EFS = interp_terms(*both)
        g = {'uma': N26.uma_geom, 'litraj': N26.litraj_geom, 'lit': N26.lit_geom}[kind](*args)
        dL1 = l1_terms(*g)
        return (key, [EI1.astype(np.float32), EIS.astype(np.float32), EFS.astype(np.float32), dL1.astype(np.float32)])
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
        np.savez_compressed(OUT/f'terms_{name}.npz', ids=np.array([r[0] for r in ok]), EI1=np.stack([r[1][0] for r in ok]),
                            EIS=np.stack([r[1][1] for r in ok]), EFS=np.stack([r[1][2] for r in ok]), dL1=np.stack([r[1][3] for r in ok]))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:3], flush=True)


# ---------------- analysis ----------------
SETS = ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']
mm = N26.minimax


def attach(S):
    N26.attach(S)
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = np.load(OUT/f'terms_{name}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids'])
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            gi = key.reindex(ids.astype(str).to_numpy()).to_numpy(); ok = np.isfinite(gi); g2 = np.where(ok, gi, 0).astype(int)
            for k in ['EI1', 'EIS', 'EFS', 'dL1']:
                a = z[k][g2].astype(float); a[~ok] = np.nan; S[s][k] = a
            S[s]['missing30'] = int((~ok).sum())
    for k in SETS:
        s = S[k]; E = s['Ec_n'] + 0.1*s['Es_n']; s['Ev1'] = E; s['ESB'] = mm(E)


def cand(s, c, w=None):
    if c == 'I1': return mm(s['EI1'])
    if c == 'C_IS': return mm(s['EIS'])
    if c == 'C_FS': return mm(s['EFS'])
    if c == 'L1': return mm(s['Ev1'] + s['dL1'][:, KAPPAS.index(w)])
    raise KeyError(c)


def dd(s, a, b, level):
    y, ion, grp = s['y'], s['ion'], s['grp']
    lo, hi = N27.boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(b, y, ion, t), grp, level, SEED)
    return C25.pooled(a, y, ion) - C25.pooled(b, y, ion), lo, hi


def wd(s, a, b, level=0.95):
    y, grp = s['y'], s['grp']
    w0, w1 = D29.within(b, y, grp), D29.within(a, y, grp)
    if not np.isfinite(w0): return np.nan, np.nan, np.nan
    lo, hi = N27.boot(lambda t: D29.within(a, y, grp, t) - D29.within(b, y, grp, t), grp, level, SEED)
    return w1 - w0, lo, hi


def screen():
    S = C25.load_sets(); attach(S); dev = S['UMA-dev']; y, ion = dev['y'], dev['ion']; rows = []
    chk = {k: C25.sp(cand(S[k], 'C_IS'), S[k]['ESB']) for k in SETS}
    sc = {k: C25.pooled(cand(dev, 'L1', k), y, ion) for k in KAPPAS}; kb = max(sc, key=sc.get)
    for c, w in [('I1', None), ('L1', kb)]:
        a = cand(dev, c, w); d, lo, hi = dd(dev, a, dev['ESB'], 0.95); wdv = wd(dev, a, dev['ESB'])
        rows.append({'cand': c, 'w': w, 'dev_rho': C25.pooled(a, y, ion), 'd': d, 'lo95': lo, 'hi95': hi, 'within_d': wdv[0],
                     'within_lo': wdv[1], 'within_hi': wdv[2], 'passed': bool(lo > 0 and wdv[0] > 0)})
    R = pd.DataFrame(rows); R.to_csv(OUT/'screen_dev.csv', index=False)
    fz = {'ESB v1.0 dev rho': C25.pooled(dev['ESB'], y, ion), 'L1 kappa scan': sc, 'check rho(C_IS, v1.0)': chk,
          'missing': {k: S[k]['missing30'] for k in SETS}, 'chosen': [{'cand': r.cand, 'w': r.w} for r in R.itertuples() if r.passed]}
    (OUT/'frozen.json').write_text(json.dumps(fz, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); print(R.round(4).to_string(index=False)); print(json.dumps(fz, indent=1, default=float, ensure_ascii=False))


def confirm():
    fz = json.loads((OUT/'frozen.json').read_text()); ch = [(x['cand'], x['w']) for x in fz['chosen']]
    S = C25.load_sets(); attach(S); m = max(len(ch), 1); level = 1 - 0.05/m; rows = []
    for nm in SETS:
        s = S[nm]
        for c, w in ch + [('C_IS', None), ('C_FS', None)] + ([] if any(c == 'I1' for c, _ in ch) else [('I1', None)]) + ([] if any(c == 'L1' for c, _ in ch) else [('L1', 1.0)]):
            a = cand(s, c, w); d, lo, hi = dd(s, a, s['ESB'], level if (c, w) in ch else 0.95)
            r = {'set': nm, 'variant': c, 'w': w, 'confirmatory': (c, w) in ch, 'rho': C25.pooled(a, s['y'], s['ion']), 'ESB v1.0': C25.pooled(s['ESB'], s['y'], s['ion']),
                 'd': d, 'lo': lo, 'hi': hi, 'AUC': C25.macro_auc(a, s['y'], s['ion'])}
            if (c, w) in ch:
                _, l22, h22 = dd(s, a, s['ESB'], 1 - 0.05/N_ALL); r.update(lo_all22=l22, hi_all22=h22)
            r.update(dict(zip(['within_d', 'within_lo', 'within_hi'], wd(s, a, s['ESB']))))
            rows.append(r)
        if nm == 'LiTraj':
            a, b = cand(s, 'I1'), cand(s, 'C_IS'); d, lo, hi = dd(s, a, b, 0.95)
            rows.append({'set': nm, 'variant': 'I1 − C_IS (interpolation effect)', 'd': d, 'lo': lo, 'hi': hi})
    R = pd.DataFrame(rows); R.to_csv(OUT/'confirm.csv', index=False); verdict = {}
    for c, w in ch:
        tt = R[(R.variant == c) & R.confirmatory & R.set.isin(['UMA-final', 'LiTraj', 'Lit'])]
        verdict[c] = {'w': w, 'n_pos': int((tt.lo > 0).sum()), 'n_neg': int((tt.hi < 0).sum()), 'supported': bool((tt.lo > 0).sum() >= 2 and (tt.hi < 0).sum() == 0),
                      'supported with all-22 Bonferroni': bool((tt.lo_all22 > 0).sum() >= 2 and (tt.hi_all22 < 0).sum() == 0)}
    (OUT/'summary.json').write_text(json.dumps({'level': level, 'verdict': verdict}, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); print(json.dumps({'level': level, 'verdict': verdict}, indent=1, default=float)); print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    {'features': features, 'screen': screen, 'confirm': confirm}[sys.argv[1]]()
