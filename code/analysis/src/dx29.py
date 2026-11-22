"""Round 29 (protocol: experiments/dx29/protocol.md): robustness and mechanism checks of the local covalency ΔX (round 28).
  experiments/feature_venv/bin/python -W ignore -m src.dx29 features
  experiments/feature_venv/bin/python -W ignore -m src.dx29 analyse
"""
import json
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .common import ROOT
from .surrogate_round15 import ANION_R, CUT
from . import litraj20 as L20
from . import em22 as E22
from . import components25 as C25
from . import novel26 as N26
from . import novel27 as N27
from . import novel28 as N28

OUT = ROOT/'experiments/dx29'
SEED = 62900
XP = N28.XP
VARS = ['base', 'rc3', 'rc5', 'mid_anions', 'qweight', 'incl_mobile', 'glob8', 'anion_X', 'cation_X']
TM = {'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
      'La', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg'}


def mx(els, w=None):
    v = np.array([XP.get(e) if XP.get(e) is not None else np.nan for e in els], dtype=float)
    if w is None: w = np.ones(len(v))
    m = np.isfinite(v) & (w > 0)
    return float((v[m]*w[m]).sum()/w[m].sum()) if m.any() else np.nan


def scal(pts, cart, el, rref, q, cat, qm, mob, x0, x1, cut):
    an = np.array([x in ANION_R for x in el]); mid = 0.5*(x0 + x1); dm = np.linalg.norm(cart - mid, axis=1)
    cu = np.array([cut.get(x, np.nan) for x in el], dtype=float)
    end = np.zeros(len(el), bool)
    for x in (x0, x1): end |= an & np.isfinite(cu) & (np.linalg.norm(cart - x, axis=1) <= cu)
    fw = cat & (el != mob)
    A = mx(el[end]); out = {}
    out['base'] = A - mx(el[fw & (dm <= 4.0)])
    out['rc3'] = A - mx(el[fw & (dm <= 3.0)])
    out['rc5'] = A - mx(el[fw & (dm <= 5.0)])
    out['mid_anions'] = mx(el[an & (dm <= 3.5)]) - mx(el[fw & (dm <= 4.0)])
    out['qweight'] = mx(el[end], np.abs(q[end])) - mx(el[fw & (dm <= 4.0)], np.abs(q[fw & (dm <= 4.0)]))
    out['incl_mobile'] = A - mx(el[cat & (dm <= 4.0)])
    out['glob8'] = mx(el[an & (dm <= 8.0)]) - mx(el[fw & (dm <= 8.0)])
    out['anion_X'] = A
    out['cation_X'] = -mx(el[fw & (dm <= 4.0)])
    return [out[k] for k in VARS]


def job(a):
    kind, key, args, cutd = a
    try:
        g = {'uma': N26.uma_geom, 'litraj': N26.litraj_geom, 'lit': N26.lit_geom}[kind](*args)
        return (key, scal(*g, cutd))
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
        if (OUT/f'dx_{name}.csv').exists(): continue
        with Pool(6) as p: res = p.map(job, args, chunksize=16)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r for r in res if isinstance(r[1], str)]
        pd.DataFrame([[r[0], *r[1]] for r in ok], columns=['id'] + VARS).to_csv(OUT/f'dx_{name}.csv', index=False)
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:2], flush=True)


# ---------------- analysis ----------------
SETS = ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']


def attach(S):
    N28.attach(S)
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = pd.read_csv(OUT/f'dx_{name}.csv', dtype={'id': str}).set_index('id')
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            zz = z.reindex(ids.astype(str).to_numpy())
            for c in VARS: S[s]['dx_' + c] = zz[c].to_numpy(float)
        for s in sets:
            t = S[s]['t']
            if 'formula' in t: f = t.formula
            elif 'chemsys' in t: f = t.chemsys
            else: f = t.pristine_formula
            S[s]['has_tm'] = f.astype(str).map(lambda x: bool(set(re.findall(r'[A-Z][a-z]?', x)) & TM)).to_numpy()


def sc(s, feat, w):
    return N27.zs(s['ESB'], s['ion']) + w*np.nan_to_num(N27.zs(feat, s['ion']), nan=0.0)


def dpool(s, a, idx=None):
    y, ion, grp = s['y'], s['ion'], s['grp']; b = s['ESB']
    if idx is not None: a, b, y, ion, grp = a[idx], b[idx], y[idx], ion[idx], grp[idx]
    lo, hi = N27.boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(b, y, ion, t), grp, 0.95, SEED)
    return C25.pooled(a, y, ion) - C25.pooled(b, y, ion), lo, hi


def within(v, y, grp, idx=None):
    if idx is not None: v, y, grp = v[idx], y[idx], grp[idx]
    num = den = 0.0
    for g in np.unique(grp):
        m = (grp == g) & np.isfinite(v)
        if m.sum() >= 5 and np.ptp(v[m]) > 0 and np.ptp(y[m]) > 0:
            r = np.corrcoef(rankdata(v[m]), rankdata(y[m]))[0, 1]; num += r*m.sum(); den += m.sum()
    return num/den if den else np.nan


def analyse():
    S = C25.load_sets(); attach(S); rows = []
    chk = {k: float(np.nanmax(np.abs(S[k]['dx_base'] - S[k]['T5']))) for k in SETS}
    def add(test, variant, nm, d, lo, hi, **kw): rows.append({'test': test, 'variant': variant, 'set': nm, 'd': d, 'lo95': lo, 'hi95': hi, **kw})
    for nm in SETS:
        s = S[nm]
        # R1
        for w in [0.05, 0.1, 0.2, 0.3, 0.5]: add('R1 weight', f'w={w}', nm, *dpool(s, sc(s, s['dx_base'], w)))
        # R2
        for v in ['rc3', 'rc5', 'mid_anions', 'qweight', 'incl_mobile']: add('R2 definition', v, nm, *dpool(s, sc(s, s['dx_' + v], 0.2)))
        # R3
        add('R3 local vs composition', 'composition ΔX_8Å (vs ESB)', nm, *dpool(s, sc(s, s['dx_glob8'], 0.2)))
        a = sc(s, s['dx_base'], 0.2); g8 = sc(s, s['dx_glob8'], 0.2); y, ion, grp = s['y'], s['ion'], s['grp']
        lo, hi = N27.boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(g8, y, ion, t), grp, 0.95, SEED)
        add('R3 local vs composition', 'local − composition', nm, C25.pooled(a, y, ion) - C25.pooled(g8, y, ion), lo, hi)
        # R4
        if nm != 'Lit':
            wb, wa = within(s['ESB'], y, grp), within(a, y, grp)
            lo, hi = N27.boot(lambda t: within(a, y, grp, t) - within(s['ESB'], y, grp, t), grp, 0.95, SEED)
            add('R4 within structure', 'within-structure ρ', nm, wa - wb, lo, hi, base=wb, new=wa)
        # R6 strata
        ch = s['t'].chem.to_numpy()
        for lab, m in [('oxides only', ch == 'oxide'), ('with TM', s['has_tm']), ('without TM', ~s['has_tm'])]:
            idx = np.where(m)[0]
            if len(idx) >= 30: add('R6 strata', lab, nm, *dpool(s, a, idx), n=len(idx))
        # R8 per ion
        for io in np.unique(ion):
            idx = np.where(ion == io)[0]; add('R8 per ion', io, nm, *dpool(s, a, idx), n=len(idx))
    # R5: choose sign on UMA-dev
    dev = S['UMA-dev']; sign = {}
    for part in ['anion_X', 'cation_X']:
        sign[part] = max([0.2, -0.2], key=lambda w: C25.pooled(sc(dev, dev['dx_' + part], w), dev['y'], dev['ion']))
        for nm in SETS: add('R5 parts', f'{part} only (w={sign[part]})', nm, *dpool(S[nm], sc(S[nm], S[nm]['dx_' + part], sign[part])))
    # R7 covalency-modulated electrostatics
    med = float(np.nanmedian(dev['dx_base']));
    for nm in SETS:
        s = S[nm]; k = s['dx_base']/med; k = np.where(np.isfinite(k) & (k > 0), k, 1.0)
        add('R7 mechanism', 'κ_X·E_el + 0.1·E_st', nm, *dpool(s, N26.minimax(k[:, None]*s['Ec_n'] + 0.1*s['Es_n'])))
        add('R7 mechanism', 'κ_X·E_el only vs E_el only (Δ)', nm, C25.pooled(N26.minimax(k[:, None]*s['Ec_n']), s['y'], s['ion']) - C25.pooled(N26.minimax(s['Ec_n']), s['y'], s['ion']), np.nan, np.nan)
    R = pd.DataFrame(rows); R.to_csv(OUT/'results.csv', index=False)
    summ = {'check max |ΔX here − round 28|': chk, 'dev median ΔX': med, 'R5 signs': sign,
            'missing ΔX fraction': {k: float(np.isnan(S[k]['dx_base']).mean()) for k in SETS}}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(json.dumps(summ, indent=1, default=float, ensure_ascii=False))
    P = R.pivot_table(index=['test', 'variant'], columns='set', values='d', sort=False)
    print(P[SETS].round(3).to_string())
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    {'features': features, 'analyse': analyse}[sys.argv[1]]()
