"""Round 22 (pre-registered: experiments/em22/protocol.md): ESB v1.0 across ions on the literature DFT-NEB set.
Run after src/em22_run.py prepare + dd:  experiments/feature_venv/bin/python -W ignore -m src.em22
"""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata, spearmanr

from .c2_fast import _offsets, NSLICE, RHO, LAM
from .common import ROOT, composition_key
from .coulomb_round14 import THR, macro_auc
from .dd_free_eval import match

OUT = ROOT/'experiments/em22'
SRC = ROOT/'data/external/em_dataset/EM-COMPLETE-DATASET-WITH-METADATA.json'
MAIN = ['Li', 'Na', 'K', 'Mg']
QM = {'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Mg': 2.0, 'Ca': 2.0, 'Zn': 2.0, 'Sr': 2.0, 'Al': 3.0, 'Rb': 1.0}
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
REDOX = {'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Mo', 'Ru', 'Rh', 'Pd', 'Os', 'Ir', 'Pt', 'Au', 'Ag'}
SI = ROOT/'experiments/uma_neb/si_csv'
CUT = {ion: pd.read_csv(SI/f'S5_{ion}.csv').set_index('Element')['1st_neigh_cutoff'].to_dict() for ion in MAIN}
NB, SEED = 5000, 61170
_DATA = None


def entry(jid):
    global _DATA
    if _DATA is None: _DATA = {int(e['jid']): e for e in json.loads(SRC.read_text())}
    return _DATA[jid]


def frac_of(s):
    L = np.array(s['lattice_mat'], float); X = np.array(s['coords'], float)
    return L, (X @ np.linalg.inv(L) if s['cartesian'] in (True, 'True', 'true') else X), np.array(s['elements'])


def cloud(lat, pos, reach):
    sp = [abs(np.linalg.det(lat))/np.linalg.norm(np.cross(lat[(a+1) % 3], lat[(a+2) % 3])) for a in range(3)]
    n = [int(math.ceil(reach/x)) + 1 for x in sp]
    sh = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    return (pos[None, :, :] + (sh @ lat)[:, None, :]).reshape(-1, 3), len(sh)


def job(a):
    jid, ion, ox = a
    try:
        e = entry(jid); L, f0, el = frac_of(e['structure_ini']); f1 = frac_of(e['structure_fin'])[1]
        df = f1 - f0; df -= np.round(df); disp = np.linalg.norm(df @ L, axis=1); k = int(np.argmax(disp))
        x0 = f0[k] @ L; H = df[k] @ L; x1 = x0 + H; Lh = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1)
        keep = np.arange(len(el)) != k
        cart, nimg = cloud(L, f0[keep] @ L, 0.5*Lh + 1.5 + 6.5 + 1.0); els = np.tile(el[keep], nimg)
        near = np.linalg.norm(cart - mid, axis=1) <= 0.5*Lh + 1.5 + 6.5; cart, els = cart[near], els[near]
        q = np.array([ox.get(x, 0.0) for x in els]); cat = np.array([x not in ANIONS for x in els])
        d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1)
        cut = CUT.get(ion, {}); rref = np.full(len(els), np.nan); ref = {}
        for x in set(els):
            c = cut.get(x)
            if c is None or not np.isfinite(c): continue
            m = els == x; v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
            if len(v): rref[m] = v.mean(); ref[x] = v.mean()
        off = _offsets(H/Lh); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); no = len(off)
        pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
        D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3)
        ok = np.isfinite(rref); Es = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
        Ec = QM[ion]*(q[cat][None]*erfc(D[:, cat]/RHO)/D[:, cat]).sum(1)

        def esb(Ev):
            g = Ev[2:].reshape(NSLICE, no); return float(g.min(1).max() - (Ev[0] + Ev[1])/2), g

        def dd_at(p):
            dp = np.linalg.norm(cart - p, axis=1); vals = [ref[x] - dp[els == x].min() for x in ref]
            return float(max(vals)) if vals else np.nan
        rec = {'jid': jid, 'ESB_elec_only': esb(Ec)[0], 'hop_A': Lh}
        if ion in MAIN and ref:
            v, g = esb(Ec + LAM*Es); si = int(np.argmax(g.min(1))); p = pts[2 + si*no + int(np.argmin(g[si]))]
            line = x0 + np.linspace(0.02, 0.98, 49)[:, None]*H
            Dl = np.linalg.norm(line[:, None] - cart[None], axis=-1)
            dd_lin = max(ref[x] - Dl[:, els == x].min() for x in ref)
            rec.update(ESB=v, ESB_steric_only=esb(Es)[0], dd_at_ESB_TS=dd_at(p), dd_lin=float(dd_lin))
        return rec
    except Exception as ex:
        return {'jid': jid, 'error': repr(ex)}


def dd_author(jid):
    p = OUT/'dd'/f'{jid}.json'
    if not p.exists(): return {'jid': jid, 'dd_status': 'missing'}
    r = json.loads(p.read_text())
    if r.get('status') == 'error' or 'pair_frac' not in r: return {'jid': jid, 'dd_status': 'error'}
    if np.array(r['pair_frac']).ndim != 3: return {'jid': jid, 'dd_status': 'no hop pairs'}
    e = entry(jid); L, f0, el = frac_of(e['structure_ini']); f1 = frac_of(e['structure_fin'])[1]
    df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
    m = match(r, L, f0[k] % 1.0, df[k])
    if m is None or m[0] is None: return {'jid': jid, 'dd_status': 'unmatched'}
    return {'jid': jid, 'dd_status': 'matched', 'dd_author': float(m[0])}


def rq(x): return rankdata(x)/len(x)


def _sp(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def per_ion_rho(d, col, idx=None):
    """{ion: (Spearman rho vs target, n)}; idx = row positions (bootstrap draws may repeat rows)."""
    v = d[col].to_numpy(float); y = d.target.to_numpy(float); io = d.ion.to_numpy()
    if idx is not None: v, y, io = v[idx], y[idx], io[idx]
    out = {}
    for ion in MAIN:
        m = (io == ion) & np.isfinite(v); a, b = v[m], y[m]
        out[ion] = (_sp(a, b) if len(a) >= 5 and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan, int(m.sum()))
    return out


def pooled(pr):
    v = [(r, n) for r, n in pr.values() if np.isfinite(r)]
    return sum(r*n for r, n in v)/sum(n for _, n in v) if v else np.nan


def main():
    bycomp = len(sys.argv) > 1 and sys.argv[1] == 'composition'      # deviation D1: cluster by pristine composition
    sfx = '_bycomp' if bycomp else ''
    T = pd.read_csv(OUT/'entries.csv'); ox = json.loads((OUT/'oxidation.json').read_text())
    T = T[T.reason.isna()].copy() if 'reason' in T else T
    cache = OUT/'features.csv'
    if cache.exists(): F = pd.read_csv(cache)
    else:
        args = [(int(j), i, ox[str(int(j))]) for j, i in zip(T.jid, T.ion)]
        with Pool(3) as p: F = pd.DataFrame(p.map(job, args, chunksize=4))
        F.to_csv(cache, index=False)
    A = pd.DataFrame([dd_author(int(j)) for j in T[T.ion.isin(MAIN)].jid])
    d = T.merge(F.drop(columns=['hop_A']), on='jid', how='left').merge(A, on='jid', how='left')
    summ = {'usable': len(T), 'feature_errors': int(F.error.notna().sum()) if 'error' in F else 0,
            'dd_status': A.dd_status.value_counts().to_dict()}
    x = d[d.ion.isin(MAIN) & d.ESB.notna()].copy().reset_index(drop=True)
    x['combo'] = np.nan
    for ion in MAIN:
        m = x.ion == ion; x.loc[m, 'combo'] = 0.5*(rq(x.loc[m, 'ESB']) + rq(x.loc[m, 'dd_at_ESB_TS']))
    x['redox_TM'] = x.pristine_formula.map(lambda f: bool(set(composition_key(f).replace('|', ':').split(':')[::2]) & REDOX))
    uma = pd.read_csv(ROOT/'experiments/uma_neb/structures.csv'); uk = set(uma.formula.map(composition_key))
    x['in_uma_dev'] = x.pristine_formula.map(composition_key).isin(uk)
    x.to_csv(OUT/'analysis_table.csv', index=False)
    summ.update(main_n=len(x), per_ion_n=x.ion.value_counts().to_dict(), systems=int(x.sys_name.nunique()),
                matched_n=int((x.dd_status == 'matched').sum()), in_uma_dev=int(x.in_uma_dev.sum()))
    desc = ['ESB', 'combo', 'dd_at_ESB_TS', 'dd_author', 'dd_lin', 'hop_A', 'ESB_elec_only', 'ESB_steric_only']
    x['cluster'] = x.pristine_formula.map(composition_key) if bycomp else x.sys_name
    summ['clusters'] = int(x.cluster.nunique())
    g = x.cluster.to_numpy(); ug = np.unique(g); ix = {u: np.where(g == u)[0] for u in ug}
    matched = np.where((x.dd_status == 'matched').to_numpy())[0]
    rng = np.random.default_rng(SEED); B = {('all', c): [] for c in desc}; B.update({('matched', c): [] for c in desc})
    BI = {(ion, c): [] for ion in MAIN for c in desc}
    mset = set(matched)
    for _ in range(NB):
        t = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))]); tm = np.array([i for i in t if i in mset])
        for c in desc:
            pr = per_ion_rho(x, c, t); B[('all', c)].append(pooled(pr))
            for ion in MAIN: BI[(ion, c)].append(pr[ion][0])
            B[('matched', c)].append(pooled(per_ion_rho(x, c, tm)) if len(tm) else np.nan)
    B = {k: np.array(v) for k, v in B.items()}; BI = {k: np.array(v) for k, v in BI.items()}

    def ci(a): a = a[np.isfinite(a)]; return (float(np.quantile(a, .025)), float(np.quantile(a, .975)), len(a))
    rows = []
    for c in desc:
        for sub, idx in [('all', None), ('matched', matched)]:
            pr = per_ion_rho(x, c, idx); lo, hi, nb = ci(B[(sub, c)])
            r = {'descriptor': c, 'subset': sub, 'pooled_within_ion_rho': pooled(pr), 'lo95': lo, 'hi95': hi}
            for ion in MAIN:
                r[f'rho_{ion}'] = pr[ion][0]; r[f'n_{ion}'] = pr[ion][1]
                h = (x if idx is None else x.iloc[idx]); h = h[(h.ion == ion)][[c, 'target']].dropna()
                low = (h.target < THR[ion]).astype(int)
                r[f'AUC_{ion}'] = macro_auc(low, -h[c].to_numpy()) if 0 < low.sum() < len(low) else np.nan
            if sub == 'all':
                for ion in MAIN: r[f'lo95_{ion}'], r[f'hi95_{ion}'], _ = ci(BI[(ion, c)])
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/f'results{sfx}.csv', index=False)

    def diff(sub, a, b):
        dv = B[(sub, a)] - B[(sub, b)]; dv = dv[np.isfinite(dv)]
        pt = pooled(per_ion_rho(x, a, None if sub == 'all' else matched)) - pooled(per_ion_rho(x, b, None if sub == 'all' else matched))
        lo, hi = np.quantile(dv, [.025, .975]); return {'point': float(pt), 'lo95': float(lo), 'hi95': float(hi), 'pass': bool(lo > 0), 'n_boot': len(dv)}
    summ['H1 ESB − Δd(author), matched'] = diff('matched', 'ESB', 'dd_author')
    h2 = {ion: ci(BI[(ion, 'ESB')])[:2] for ion in MAIN}
    summ['H2 ESB per-ion CI'] = {ion: [float(per_ion_rho(x, 'ESB')[ion][0]), *h2[ion]] for ion in MAIN}
    summ['H2 pass'] = bool(sum(h2[ion][0] > 0 for ion in MAIN) >= 3)
    summ['H3 ESB − hop, all'] = diff('all', 'ESB', 'hop_A')
    summ['desc combo − Δd(author), matched'] = diff('matched', 'combo', 'dd_author')
    summ['desc ESB − Δd_lin, all'] = diff('all', 'ESB', 'dd_lin')
    summ['desc ESB − Δd@ESB-TS, all'] = diff('all', 'ESB', 'dd_at_ESB_TS')
    sub = []
    for nm, m in [('GGA only', x.XC == 'GGA'), ('redox TM', x.redox_TM), ('no redox TM', ~x.redox_TM), ('not in UMA dev compositions', ~x.in_uma_dev)]:
        h = x[m].reset_index(drop=True); r = {'subset': nm, 'n': len(h)}
        for c in ['ESB', 'combo', 'dd_author', 'dd_lin', 'hop_A', 'ESB_elec_only', 'ESB_steric_only']:
            r[c] = pooled(per_ion_rho(h, c))
        sub.append(r)
    S = pd.DataFrame(sub); S.to_csv(OUT/f'subsets{sfx}.csv', index=False)
    ex = d[~d.ion.isin(MAIN)]
    expl = []
    for ion, h in ex.groupby('ion'):
        h = h[['ESB_elec_only', 'hop_A', 'target']].dropna()
        if len(h) >= 5:
            expl.append({'ion': ion, 'n': len(h), 'systems': int(d[d.ion == ion].sys_name.nunique()), 'rho_ESB_elec_only': spearmanr(h.ESB_elec_only, h.target).statistic,
                         'rho_hop': spearmanr(h.hop_A, h.target).statistic})
    E = pd.DataFrame(expl); E.to_csv(OUT/f'exploratory_other_ions{sfx}.csv', index=False)
    (OUT/f'summary{sfx}.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
    print(json.dumps(summ, indent=1, default=float))
    print(R[[c for c in R.columns if not c.startswith(('lo95_', 'hi95_', 'n_'))]].round(3).to_string(index=False))
    print(S.round(3).to_string(index=False)); print(E.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
