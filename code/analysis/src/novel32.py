"""Round 32 (pre-registered: experiments/novel32/protocol.md): IDPP-interpolated framework (I2a framework only, I2b with mover).
  experiments/feature_venv/bin/python -W ignore -m src.novel32 features
  experiments/feature_venv/bin/python -W ignore -m src.novel32 screen
  experiments/feature_venv/bin/python -W ignore -m src.novel32 confirm
"""
import json
import math
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import ROOT
from .c2_fast import NSLICE
from .uma_neb_inventory import read_poscar
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from .neighbour23 import SH, grid, UMA_ZIP
from . import litraj20 as L20
from . import em22 as E22
from . import components25 as C25
from . import novel26 as N26
from . import novel27 as N27
from . import novel30 as N30
from . import dx29 as D29

OUT = ROOT/'experiments/novel32'
NO = 81
RC = 5.0
SEED = 63200
N_ALL = 27


# ---------- geometry in the unit cell ----------
def uma_cell(icsd, path, ion):
    z = zipfile.ZipFile(UMA_ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    P0 = f0 @ lat; P1 = (f0 + df) @ lat; shifts = SH @ lat
    ox = OXI[icsd]
    return dict(lat=lat, P0=P0, P1=P1, k=k, sp=sp, shifts=shifts, reach=None, ox=ox, anions=set(ANION_R), qm=Q_ION[ion], cut=CUT[ion])


def _shifts(lat, reach):
    sp = [abs(np.linalg.det(lat))/np.linalg.norm(np.cross(lat[(a+1) % 3], lat[(a+2) % 3])) for a in range(3)]
    n = [int(math.ceil(reach/x)) + 1 for x in sp]
    sh = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    return sh @ lat


def litraj_cell(edge):
    z = zipfile.ZipFile(L20.ZIP)
    init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode()); rel = L20.read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
    lat = init[0][0]; k, _, _ = L20.mover(init); sp = rel[0][1]
    P0 = rel[0][2]; d = (rel[-1][2] - P0) @ np.linalg.inv(lat); d -= np.round(d); P1 = P0 + d @ lat
    L = float(np.linalg.norm(P1[k] - P0[k]))
    return dict(lat=lat, P0=P0, P1=P1, k=k, sp=sp, shifts=_shifts(lat, 0.5*L + 1.5 + 6.5 + 1.0), ox=L20.OXI[edge], anions=L20.ANIONS, qm=1.0, cut=L20.CUT)


def lit_cell(jid, ion, ox):
    e = E22.entry(jid); L, f0, el = E22.frac_of(e['structure_ini']); f1 = E22.frac_of(e['structure_fin'])[1]
    df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
    P0 = f0 @ L; P1 = (f0 + df) @ L; Lh = float(np.linalg.norm(P1[k] - P0[k]))
    return dict(lat=L, P0=P0, P1=P1, k=k, sp=np.array(el), shifts=_shifts(L, 0.5*Lh + 1.5 + 6.5 + 1.0), ox=ox, anions=E22.ANIONS, qm=E22.QM[ion], cut=E22.CUT[ion])


def cloud(c, X):
    return (X[None] + c['shifts'][:, None]).reshape(-1, 3)


# ---------- IDPP ----------
def idpp_pairs(lat, X0, X1):
    n = len(X0); T = _shifts(lat, RC); I, J, TT, d0, d1 = [], [], [], [], []
    for t in T:
        pos = next((v for v in np.round(t @ np.linalg.inv(lat)).astype(int) if v != 0), 0) > 0
        if not pos and np.any(np.abs(t) > 1e-9): continue
        V0 = X0[None] + t - X0[:, None]; D0 = np.linalg.norm(V0, axis=-1)
        m = (D0 > 1e-6) & (D0 < RC)
        if not np.any(np.abs(t) > 1e-9): m &= np.triu(np.ones((n, n), bool), 1)
        i, j = np.where(m)
        if not len(i): continue
        I.append(i); J.append(j); TT.append(np.repeat(t[None], len(i), 0)); d0.append(D0[i, j])
        d1.append(np.linalg.norm(X1[j] + t - X1[i], axis=1))
    return np.concatenate(I), np.concatenate(J), np.concatenate(TT), np.concatenate(d0), np.concatenate(d1)


def idpp_image(Xlin, I, J, TT, dt):
    n = len(Xlin); w = dt**-4.0
    def f(x):
        R = x.reshape(n, 3); v = R[J] + TT - R[I]; r = np.linalg.norm(v, axis=1); e = r - dt
        g = (2*w*e/np.maximum(r, 1e-9))[:, None]*v; G = np.zeros((n, 3))
        for c in range(3): G[:, c] = np.bincount(J, g[:, c], n) - np.bincount(I, g[:, c], n)
        return float((w*e*e).sum()), G.ravel()
    res = minimize(f, Xlin.ravel(), jac=True, method='L-BFGS-B', options={'maxiter': 300})
    R = res.x.reshape(n, 3); return R - R.mean(0) + Xlin.mean(0), res.nit


def terms(c):
    P0, P1, k, sp = c['P0'], c['P1'], c['k'], c['sp']; x0, x1 = P0[k], P1[k]; L = float(np.linalg.norm(x1 - x0)); mid = 0.5*(x0 + x1)
    keep = np.arange(len(sp)) != k
    cI = cloud(c, P0[keep]); cF = cloud(c, P1[keep]); el = np.tile(sp[keep], len(c['shifts']))
    mask = np.linalg.norm(cI - mid, axis=1) <= 0.5*L + 1.5 + 6.5
    cI, cF, el = cI[mask], cF[mask], el[mask]
    q = np.array([c['ox'].get(e, 0.0) for e in el]); cat = np.array([e not in c['anions'] for e in el])
    rI = N30.refs2(cI, cF, el, x0, x1, c['cut']); pts, _ = grid(x0, x1 - x0); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    pa = idpp_pairs(c['lat'], P0[keep], P1[keep]); pb = idpp_pairs(c['lat'], P0, P1)
    E = {nm: np.empty(len(pts)) for nm in ['lin', 'I2a', 'I2b']}
    for nm in E:
        E[nm][0] = N30.ec_es(pts[:1], cI, rI, q, cat, c['qm'])[0]; E[nm][1] = N30.ec_es(pts[1:2], cF, rI, q, cat, c['qm'])[0]
    dev, nits = {'I2a': [], 'I2b': []}, []
    for j, s in enumerate(sl):
        a = 2 + j*NO; P = pts[a:a + NO]
        Xa_lin = P0[keep] + s*(P1[keep] - P0[keep]); Xb_lin = P0 + s*(P1 - P0)
        Ra, na = idpp_image(Xa_lin, pa[0], pa[1], pa[2], (1 - s)*pa[3] + s*pa[4])
        Rb, nb = idpp_image(Xb_lin, pb[0], pb[1], pb[2], (1 - s)*pb[3] + s*pb[4]); Rb = Rb[keep]; nits += [na, nb]
        for nm, X in [('lin', Xa_lin), ('I2a', Ra), ('I2b', Rb)]:
            E[nm][a:a + NO] = N30.ec_es(P, cloud(c, X)[mask], rI, q, cat, c['qm'])
        near = np.linalg.norm(Xa_lin - mid, axis=1) <= 5.0
        dev['I2a'].append(float(np.linalg.norm(Ra - Xa_lin, axis=1)[near].mean())); dev['I2b'].append(float(np.linalg.norm(Rb - Xa_lin, axis=1)[near].mean()))
    return [E['lin'].astype(np.float32), E['I2a'].astype(np.float32), E['I2b'].astype(np.float32),
            float(np.mean(dev['I2a'])), float(np.mean(dev['I2b'])), int(max(nits))]


def job(a):
    kind, key, args = a
    try:
        c = {'uma': uma_cell, 'litraj': litraj_cell, 'lit': lit_cell}[kind](*args)
        return (key, terms(c))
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
        with Pool(6) as p: res = p.map(job, args, chunksize=4)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r for r in res if isinstance(r[1], str)]
        np.savez_compressed(OUT/f'terms_{name}.npz', ids=np.array([r[0] for r in ok]), Elin=np.stack([r[1][0] for r in ok]),
                            EI2a=np.stack([r[1][1] for r in ok]), EI2b=np.stack([r[1][2] for r in ok]),
                            dev_a=np.array([r[1][3] for r in ok]), dev_b=np.array([r[1][4] for r in ok]), nit=np.array([r[1][5] for r in ok]))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:3], flush=True)


# ---------- analysis ----------
SETS = ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']
mm = N26.minimax


def attach(S):
    N30.attach(S)
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = np.load(OUT/f'terms_{name}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids'])
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            gi = key.reindex(ids.astype(str).to_numpy()).to_numpy(); ok = np.isfinite(gi); g2 = np.where(ok, gi, 0).astype(int)
            for k in ['Elin', 'EI2a', 'EI2b']:
                a = z[k][g2].astype(float); a[~ok] = np.nan; S[s][k] = a
            for k in ['dev_a', 'dev_b', 'nit']:
                a = z[k][g2].astype(float); a[~ok] = np.nan; S[s][k] = a
            S[s]['missing32'] = int((~ok).sum())
    for k in SETS:
        s = S[k]; s['I1'] = mm(s['EI1'])
        # fall back to I1 where IDPP failed, so both sides use the same paths
        for c in ['I2a', 'I2b']:
            v = mm(s['E' + c]); s[c] = np.where(np.isfinite(v), v, s['I1'])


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
    chk = {k: float(np.nanmax(np.abs(mm(S[k]['Elin']) - S[k]['I1']))) for k in SETS}
    info = {k: {'missing': S[k]['missing32'], 'mean |R_idpp − R_lin| (Å) I2a': float(np.nanmean(S[k]['dev_a'])), 'I2b': float(np.nanmean(S[k]['dev_b'])),
                'max L-BFGS iterations': float(np.nanmax(S[k]['nit']))} for k in SETS}
    rows = []
    for c in ['I2a', 'I2b']:
        a = dev[c]; d, lo, hi = dd(dev, a, dev['I1'], 0.95); wv = wd(dev, a, dev['I1'])
        rows.append({'cand': c, 'dev_rho': C25.pooled(a, y, ion), 'I1_dev': C25.pooled(dev['I1'], y, ion), 'd_vs_I1': d, 'lo95': lo, 'hi95': hi,
                     'within_d': wv[0], 'within_lo': wv[1], 'within_hi': wv[2], 'passed': bool(lo > 0 and wv[0] > 0)})
    R = pd.DataFrame(rows).sort_values('d_vs_I1', ascending=False); R.to_csv(OUT/'screen_dev.csv', index=False)
    chosen = []
    for r in R[R.passed].itertuples():
        if chosen and abs(C25.sp(dev[r.cand], dev[chosen[0]])) > 0.8: continue
        chosen.append(r.cand)
    fz = {'check max |linear rebuild − I1|': chk, 'info': info, 'chosen': chosen}
    (OUT/'frozen.json').write_text(json.dumps(fz, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); print(R.round(4).to_string(index=False)); print(json.dumps(fz, indent=1, default=float, ensure_ascii=False))


def confirm():
    fz = json.loads((OUT/'frozen.json').read_text()); ch = fz['chosen']
    S = C25.load_sets(); attach(S); m = max(len(ch), 1); level = 1 - 0.05/m; rows = []
    for nm in SETS:
        s = S[nm]
        for c in ['I2a', 'I2b']:
            conf = c in ch; a = s[c]; d, lo, hi = dd(s, a, s['I1'], level if conf else 0.95)
            r = {'set': nm, 'variant': c, 'confirmatory': conf, 'rho': C25.pooled(a, s['y'], s['ion']), 'I1': C25.pooled(s['I1'], s['y'], s['ion']),
                 'd_vs_I1': d, 'lo': lo, 'hi': hi, 'AUC': C25.macro_auc(a, s['y'], s['ion'])}
            if conf: _, l27, h27 = dd(s, a, s['I1'], 1 - 0.05/N_ALL); r.update(lo_all27=l27, hi_all27=h27)
            r.update(dict(zip(['within_d', 'within_lo', 'within_hi'], wd(s, a, s['I1'])))); rows.append(r)
            ch_ = s['t'].chem.to_numpy()
            for lvl in ['oxide', 'sulfide', 'halide']:
                idx = np.where(ch_ == lvl)[0]
                if len(idx) >= 30:
                    rows.append({'set': nm, 'variant': f'{c} | {lvl}', 'n': len(idx), 'rho': C25.pooled(a[idx], s['y'][idx], s['ion'][idx]),
                                 'I1': C25.pooled(s['I1'][idx], s['y'][idx], s['ion'][idx])})
    R = pd.DataFrame(rows); R.to_csv(OUT/'confirm.csv', index=False); verdict = {}
    for c in ch:
        tt = R[(R.variant == c) & R.set.isin(['UMA-final', 'LiTraj'])]
        verdict[c] = {'supported': bool((tt.lo > 0).all()), 'any_negative': bool((tt.hi < 0).any()), 'supported with all-27 Bonferroni': bool((tt.lo_all27 > 0).all())}
    (OUT/'summary.json').write_text(json.dumps({'level': level, 'chosen': ch, 'verdict': verdict}, indent=1, default=float))
    pd.set_option('display.width', 250); print(json.dumps({'level': level, 'chosen': ch, 'verdict': verdict}, indent=1)); print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    {'features': features, 'screen': screen, 'confirm': confirm}[sys.argv[1]]()
