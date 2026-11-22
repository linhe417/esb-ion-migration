"""Round 27 (pre-registered: experiments/novel27/protocol.md): development-only screen of 11 original descriptor candidates,
then a single confirmation of the frozen top candidates.
  experiments/feature_venv/bin/python -W ignore -m src.novel27 features
  experiments/feature_venv/bin/python -W ignore -m src.novel27 screen     # UMA-dev only -> frozen.json
  experiments/feature_venv/bin/python -W ignore -m src.novel27 confirm    # test sets, reads frozen.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata

from .common import ROOT
from .c2_fast import NSLICE
from .surrogate_round15 import ANION_R, CUT
from . import litraj20 as L20
from . import em22 as E22
from . import components25 as C25
from . import novel26 as N26

OUT = ROOT/'experiments/novel27'
NO = 81
NB, SEED = 2000, 62700
W_G2 = [0.03, 0.1, 0.3, 1.0]
W_P = [-0.5, -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 0.5]
GRID_C = ['G1', 'G2', 'G3']; SCAL_C = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
LABEL = {'G1': 'G1 line-of-sight shielded electrostatics', 'G2': 'G2 anion point-charge attraction', 'G3': 'G3 charge-weighted steric',
         'P1': 'P1 barrier width', 'P2': 'P2 transverse tightness', 'P3': 'P3 pinch energy', 'P4': 'P4 shared anions',
         'P5': 'P5 end-site well stiffness', 'P6': 'P6 concerted trigger', 'P7': 'P7 end-site asymmetry', 'P8': 'P8 path offset'}


def terms(pts, cart, el, rref, q, cat, qm, mob, x0, x1, cut):
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    an = np.array([x in ANION_R for x in el]); Ra = np.array([ANION_R.get(x, 0.0) for x in el])
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    C = np.clip(rref[ok][None] - D[:, ok], 0, None); Es = (C**2).sum(1)
    # G2
    Ean = qm*(q[an][None]*erfc(D[:, an]/1.5)/D[:, an]).sum(1)
    # G3
    g = np.where(q[ok] != 0, np.abs(q[ok])/2, 1.0); Esq = (g[None]*C**2).sum(1)
    # G1: line-of-sight shielding of each cation by anions between it and the grid point
    mid = 0.5*(x0 + x1); L = float(np.linalg.norm(x1 - x0)); rad = 0.5*L + 1.5 + 4.5
    ci = np.where(cat & (np.linalg.norm(cart - mid, axis=1) <= rad))[0]; ai = np.where(an & (np.linalg.norm(cart - mid, axis=1) <= rad))[0]
    EcS = np.zeros(len(pts))
    if len(ci):
        V = cart[ci][None] - pts[:, None]; vv = (V**2).sum(-1)                         # P x Cj
        if len(ai):
            W = cart[ai][None] - pts[:, None]; ww = (W**2).sum(-1)                     # P x A
            wv = np.einsum('pai,pci->pca', W, V)                                       # P x Cj x A
            t = wv/vv[..., None]; h2 = np.clip(ww[:, None, :] - wv**2/vv[..., None], 0, None)
            sig2 = (0.5*Ra[ai])**2
            phi = np.where((t > 0) & (t < 1), np.exp(-h2/(2*sig2[None, None])), 0.0)
            s = np.exp(np.log(np.clip(1 - phi, 1e-12, None)).sum(-1))                 # P x Cj
        else:
            s = np.ones_like(vv)
        r = np.maximum(np.sqrt(vv), 1e-3)
        EcS = qm*(s*q[ci][None]*erfc(r/1.5)/r).sum(1)
    # transition state of v1.0
    E = Ec + 0.1*Es; gg = E[2:].reshape(NSLICE, NO); b = int(np.argmax(gg.min(1))); pidx = int(np.argmin(gg[b])); ts = 2 + b*NO + pidx
    xts = pts[ts]; u = (x1 - x0)/L
    # P3 pinch energy at the TS
    cts = C[ts]; jj = np.where(cts > 0)[0]
    if len(jj):
        R = cart[ok][jj]; n = (R - xts)/np.linalg.norm(R - xts, axis=1, keepdims=True); nperp = n - (n @ u)[:, None]*u[None]
        B = np.linalg.norm((cts[jj, None]*nperp).sum(0))/cts[jj].sum(); P3 = (1 - B)*float((cts[jj]**2).sum())
    else:
        P3 = 0.0
    # P4 shared anions
    d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1)
    cu = np.array([cut.get(x, np.nan) for x in el], dtype=float)
    P4 = int((an & np.isfinite(cu) & (d0 <= cu) & (d1 <= cu)).sum())
    # P6 concerted trigger, P8 path offset
    P6 = int(((el == mob) & (np.linalg.norm(cart - xts, axis=1) <= 3.0)).sum())
    P8 = float(np.linalg.norm(pts[ts] - pts[2 + b*NO]))
    return [a.astype(np.float32) for a in (EcS, Ean, Esq)] + [P3, P4, P6, P8]


def job(a):
    kind, key, args, cutd = a
    try:
        g = {'uma': N26.uma_geom, 'litraj': N26.litraj_geom, 'lit': N26.lit_geom}[kind](*args)
        return (key, terms(*g, cutd))
    except Exception as ex:
        return (key, repr(ex))


def features():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    lit = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv'); ox = json.loads((ROOT/'experiments/em22/oxidation.json').read_text())
    jobs = {'uma': [('uma', f'{r.icsd}|{int(r.path)}|{r.ion}', (r.icsd, int(r.path), r.ion), CUT[r.ion]) for r in d.itertuples()],
            'litraj': [('litraj', e, (e,), L20.CUT) for e in lt.edge_id],
            'lit': [('lit', str(int(j)), (int(j), i, ox[str(int(j))]), E22.CUT[i]) for j, i in zip(lit.jid, lit.ion)]}
    for name, args in jobs.items():
        if (OUT/f'terms_{name}.npz').exists(): continue
        with Pool(6) as p: res = p.map(job, args, chunksize=8)
        ok = [r for r in res if not isinstance(r[1], str)]; bad = [r for r in res if isinstance(r[1], str)]
        arr = {nm: np.stack([r[1][i] for r in ok]) for i, nm in enumerate(['EcS', 'Ean', 'Esq'])}
        sc = np.array([r[1][3:] for r in ok], dtype=float)
        np.savez_compressed(OUT/f'terms_{name}.npz', ids=np.array([r[0] for r in ok]), P3=sc[:, 0], P4=sc[:, 1], P6=sc[:, 2], P8=sc[:, 3], **arr)
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:2], flush=True)


# ---------------- analysis ----------------
mm = N26.minimax


def attach(S):
    N26.attach(S)
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = np.load(OUT/f'terms_{name}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids'])
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            gi = key.reindex(ids.to_numpy()).to_numpy(); assert np.isfinite(gi).all(); gi = gi.astype(int)
            for k in ['EcS', 'Ean', 'Esq', 'P3', 'P4', 'P6', 'P8']: S[s][k] = z[k][gi].astype(float)
        for s in sets:
            x = S[s]; E = x['Ec_n'] + 0.1*x['Es_n']; g = E[:, 2:].reshape(len(E), NSLICE, NO); smin = g.min(2); ends = 0.5*(E[:, 0] + E[:, 1])
            B = smin.max(1) - ends; b = smin.argmax(1); L = x['t'].hop_A.to_numpy(float)
            x['ESB'] = B
            x['P1'] = (smin > (ends + 0.5*B)[:, None]).mean(1)
            gb = g[np.arange(len(E)), b]; x['P2'] = gb.mean(1) - gb.min(1)
            k0 = (E[:, 2] - E[:, 0])/(L/8)**2; k1 = (E[:, 2 + (NSLICE - 1)*NO] - E[:, 1])/(L/8)**2; x['P5'] = 0.5*(k0 + k1)*L**2/8
            x['P7'] = np.abs(E[:, 1] - E[:, 0])


def zs(v, ion):
    out = np.full(len(v), np.nan)
    for i in np.unique(ion):
        m = (ion == i) & np.isfinite(v); sd = v[m].std()
        out[m] = (v[m] - v[m].mean())/sd if sd > 0 else 0.0
    return out


def cand_score(s, c, w):
    if c == 'G1': return mm(s['EcS'] + 0.1*s['Es_n'])
    if c == 'G2': return mm(s['Ec_n'] + 0.1*s['Es_n'] + w*s['Ean'])
    if c == 'G3': return mm(s['Ec_n'] + 0.1*s['Esq'])
    return zs(s['ESB'], s['ion']) + w*zs(s[c], s['ion'])


def cand_alone(s, c):
    return {'G1': lambda: mm(s['EcS']), 'G2': lambda: mm(s['Ean']), 'G3': lambda: mm(s['Esq'])}.get(c, lambda: s[c])()


def boot(fn, grp, level, seed=SEED):
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(seed); out = []
    for _ in range(NB): out.append(fn(np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])))
    out = np.array(out); out = out[np.isfinite(out)]; a = (1 - level)/2
    return float(np.quantile(out, a)), float(np.quantile(out, 1 - a))


def diff(s, a, b, level):
    y, ion, grp = s['y'], s['ion'], s['grp']
    return (C25.pooled(a, y, ion) - C25.pooled(b, y, ion), *boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(b, y, ion, t), grp, level))


def screen():
    S = C25.load_sets(); attach(S); dev = S['UMA-dev']; y, ion = dev['y'], dev['ion']
    base = dev['ESB']; b0 = C25.pooled(base, y, ion); rows = []
    for c in GRID_C + SCAL_C:
        ws = W_G2 if c == 'G2' else ([None] if c in ('G1', 'G3') else W_P)
        sc = {w: C25.pooled(cand_score(dev, c, w), y, ion) for w in ws}; w = max(sc, key=sc.get)
        d, lo, hi = diff(dev, cand_score(dev, c, w), base, 0.95)
        al = cand_alone(dev, c)
        rows.append({'cand': c, 'label': LABEL[c], 'w': w, 'dev_rho': sc[w], 'd': d, 'lo95': lo, 'hi95': hi, 'passed': lo > 0,
                     'alone_rho': C25.pooled(al, y, ion), 'scan': json.dumps({str(k): round(v, 4) for k, v in sc.items()})})
    R = pd.DataFrame(rows).sort_values('d', ascending=False); R.to_csv(OUT/'screen_dev.csv', index=False)
    chosen = []
    for r in R[R.passed].itertuples():
        a = cand_alone(dev, r.cand)
        if any(abs(C25.sp(a, cand_alone(dev, c))) > 0.8 for c, _ in chosen): continue
        chosen.append((r.cand, r.w))
        if len(chosen) == 3: break
    fz = {'ESB v1.0 dev rho': b0, 'chosen': [{'cand': c, 'label': LABEL[c], 'w': w} for c, w in chosen]}
    (OUT/'frozen.json').write_text(json.dumps(fz, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    print('ESB v1.0 dev', round(b0, 4)); print(R.drop(columns='label').round(4).to_string(index=False)); print(json.dumps(fz, indent=1, default=float, ensure_ascii=False))


def confirm():
    fz = json.loads((OUT/'frozen.json').read_text()); ch = [(x['cand'], x['w']) for x in fz['chosen']]
    S = C25.load_sets(); attach(S); m = max(len(ch), 1); level = 1 - 0.05/m; rows = []; verdict = {}
    def combo(s, with_n3=False):
        E = s['Ec_n'] + 0.1*s['Es_n']; gridc = dict(ch)
        if 'G1' in gridc: E = E - s['Ec_n'] + s['EcS']
        if 'G3' in gridc: E = E - 0.1*s['Es_n'] + 0.1*s['Esq']
        if 'G2' in gridc: E = E + gridc['G2']*s['Ean']
        if with_n3: E = E + 0.3*N26.deficit(s['N_n'])
        v = mm(E); sc = [(c, w) for c, w in ch if c.startswith('P')]
        if not sc: return v
        return zs(v, s['ion']) + sum(w*zs(s[c], s['ion']) for c, w in sc)
    for nm in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']:
        s = S[nm]; base = s['ESB']
        V = {LABEL[c]: cand_score(s, c, w) for c, w in ch}
        if len(ch) >= 2: V['combination of chosen'] = combo(s)
        V['chosen + round-26 N3 (ν = 0.3)'] = combo(s, True)
        for k, a in V.items():
            d, lo, hi = diff(s, a, base, level)
            rows.append({'set': nm, 'variant': k, 'rho': C25.pooled(a, s['y'], s['ion']), 'ESB v1.0': C25.pooled(base, s['y'], s['ion']),
                         'd': d, 'lo': lo, 'hi': hi, 'AUC': C25.macro_auc(a, s['y'], s['ion'])})
    R = pd.DataFrame(rows); R.to_csv(OUT/'confirm.csv', index=False)
    for c, w in ch:
        tt = R[(R.variant == LABEL[c]) & R.set.isin(['UMA-final', 'LiTraj', 'Lit'])]
        verdict[LABEL[c]] = {'w': w, 'n_pos': int((tt.lo > 0).sum()), 'n_neg': int((tt.hi < 0).sum()), 'supported': bool((tt.lo > 0).sum() >= 2 and (tt.hi < 0).sum() == 0)}
    # descriptive: every candidate (dev-chosen weight) on every test set, 95% intervals
    scr = pd.read_csv(OUT/'screen_dev.csv'); allr = []
    for r in scr.itertuples():
        w = None if pd.isna(r.w) else float(r.w)
        for nm in ['UMA-final', 'LiTraj', 'Lit']:
            s = S[nm]; d, lo, hi = diff(s, cand_score(s, r.cand, w), s['ESB'], 0.95)
            allr.append({'cand': r.cand, 'set': nm, 'w': w, 'd': d, 'lo95': lo, 'hi95': hi, 'alone_rho': C25.pooled(cand_alone(s, r.cand), s['y'], s['ion'])})
    pd.DataFrame(allr).to_csv(OUT/'all_candidates_test_descriptive.csv', index=False)
    summ = {'level': level, 'verdict': verdict}; (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(json.dumps(summ, indent=1, default=float, ensure_ascii=False)); print(R.round(4).to_string(index=False))
    print(pd.DataFrame(allr).round(3).to_string(index=False))


if __name__ == '__main__':
    {'features': features, 'screen': screen, 'confirm': confirm}[sys.argv[1]]()
