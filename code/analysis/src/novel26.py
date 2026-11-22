"""Round 26 (pre-registered: experiments/novel26/protocol.md): original descriptors N1 (compliance-corrected steric),
N2 (anion polarisation), N3 (coordination deficit), on the v1.0 grid.
  experiments/feature_venv/bin/python -W ignore -m src.novel26 features
  experiments/feature_venv/bin/python -W ignore -m src.novel26 analyse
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

OUT = ROOT/'experiments/novel26'
NO = 81
B_BV = 0.37            # bond-valence softness (Å)
NN_FAC = 1.3           # neighbour shell for the anchoring tensor
WEIGHTS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
NB, SEED = 2000, 62600


def new_terms(pts, cart, el, rref, q, cat, qm, mob, x0, x1):
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    C = np.clip(rref[ok][None] - D[:, ok], 0, None); Es = (C**2).sum(1)
    # N1: anchoring tensor M_j for every atom that can be contracted (finite reference, near the hop)
    mid = 0.5*(x0 + x1); L = np.linalg.norm(x1 - x0)
    okidx = np.where(ok)[0]; near = np.linalg.norm(cart[okidx] - mid, axis=1) <= 0.5*L + 5.0; A = okidx[near]
    allowed = el != mob
    f = np.ones((len(pts), len(okidx)))
    if len(A):
        R = cart[allowed]; qa = q[allowed]
        V = R[None] - cart[A][:, None]; r = np.linalg.norm(V, axis=-1)            # A x Nallowed
        r = np.where(r < 1e-6, np.inf, r)
        nn = r.min(1, keepdims=True); sel = r <= NN_FAC*nn
        w = np.where(sel, np.abs(q[A][:, None]*qa[None])/r**3, 0.0)
        e = V/np.where(np.isfinite(r), r, 1.0)[..., None]
        M = np.einsum('ak,aki,akj->aij', w, e, e)                                   # A x 3 x 3
        kc = np.abs(qm*q[A])/rref[A]**3
        n = cart[A][None] - pts[:, None]; n /= np.linalg.norm(n, axis=-1, keepdims=True)   # P x A x 3
        K = np.einsum('pai,aij,paj->pa', n, M, n)
        fa = np.where((kc + K) > 0, K/np.where((kc + K) > 0, kc + K, 1.0), 1.0)
        fa = np.where(q[A][None] == 0, 1.0, fa)
        pos = np.searchsorted(okidx, A); f[:, pos] = fa
    EsC = (f*C**2).sum(1)
    # N2: anion polarisation;  N3: self-referenced bond-valence coordination
    an = np.array([x in ANION_R for x in el])
    alpha = np.array([ANION_R.get(x, 0.0)**3 for x in el])
    Ep = -(qm**2/2)*(alpha[an][None]/np.maximum(D[:, an], 1.0)**4).sum(1)
    ab = an & ok
    N = np.exp((rref[ab][None] - D[:, ab])/B_BV).sum(1)
    return [a.astype(np.float32) for a in (Ec, Es, EsC, Ep, N)] + [float(np.mean(f[C > 0])) if (C > 0).any() else np.nan]


def uma_geom(icsd, path, ion):
    z = zipfile.ZipFile(UMA_ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; H = x1 - x0; L = np.linalg.norm(H)
    keep = np.arange(len(sp)) != k
    cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
    near = np.linalg.norm(cart - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
    ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
    pts, _ = grid(x0, H)
    return pts, cart, el, refs(cart, el, x0, x1, CUT[ion]), q, cat, Q_ION[ion], ion, x0, x1


def litraj_geom(edge):
    z = zipfile.ZipFile(L20.ZIP)
    init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode())
    lat, sp, p0, _ = init[0]; k, x0, x1 = L20.mover(init)
    H = x1 - x0; L = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1); keep = np.arange(len(sp)) != k
    cart, nimg = L20.cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); el = np.tile(sp[keep], nimg)
    near = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
    ox = L20.OXI[edge]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in L20.ANIONS for e in el])
    pts, _ = grid(x0, H)
    return pts, cart, el, refs(cart, el, x0, x1, L20.CUT), q, cat, 1.0, 'Li', x0, x1


def lit_geom(jid, ion, ox):
    e = E22.entry(jid); L, f0, el = E22.frac_of(e['structure_ini']); f1 = E22.frac_of(e['structure_fin'])[1]
    df = f1 - f0; df -= np.round(df); k = int(np.argmax(np.linalg.norm(df @ L, axis=1)))
    x0 = f0[k] @ L; H = df[k] @ L; x1 = x0 + H; Lh = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1)
    keep = np.arange(len(el)) != k
    cart, nimg = E22.cloud(L, f0[keep] @ L, 0.5*Lh + 1.5 + 6.5 + 1.0); els = np.tile(el[keep], nimg)
    near = np.linalg.norm(cart - mid, axis=1) <= 0.5*Lh + 1.5 + 6.5; cart, els = cart[near], els[near]
    q = np.array([ox.get(x, 0.0) for x in els]); cat = np.array([x not in E22.ANIONS for x in els])
    pts, _ = grid(x0, H)
    return pts, cart, els, refs(cart, els, x0, x1, E22.CUT[ion]), q, cat, E22.QM[ion], ion, x0, x1


def job(a):
    kind, key, args = a
    try:
        g = {'uma': uma_geom, 'litraj': litraj_geom, 'lit': lit_geom}[kind](*args)
        return (key, new_terms(*g))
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
        arr = {nm: np.stack([r[1][i] for r in ok]) for i, nm in enumerate(['Ec', 'Es', 'EsC', 'Ep', 'N'])}
        np.savez_compressed(OUT/f'terms_{name}.npz', ids=np.array([r[0] for r in ok]), fmean=np.array([r[1][5] for r in ok]), **arr)
        # consistency with the round-25 cache
        g = np.load(ROOT/f'experiments/components25/grid_{name}.npz'); key = pd.Series(range(len(g['ids'])), index=g['ids'])
        gi = key.reindex([r[0] for r in ok]).to_numpy()
        m = np.isfinite(gi); gi = gi[m].astype(int)
        rel = lambda a, b: float(np.nanmax(np.abs(a - b)/(np.abs(b) + 1e-6)))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:2], '| matched', int(m.sum()),
              '| max rel diff Ec', rel(arr['Ec'][m], g['Ec'][gi][:, 1]), 'Es', rel(arr['Es'][m], g['Es'][gi]), flush=True)


# ---------------- analysis ----------------
def minimax(E):
    g = E[:, 2:].reshape(len(E), NSLICE, NO); return g.min(2).max(1) - 0.5*(E[:, 0] + E[:, 1])


def deficit(N):
    N0 = 0.5*(N[:, :1] + N[:, 1:2]); return np.clip(1 - N/np.where(N0 > 0, N0, np.nan), 0, None)**2


def attach(S):
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = np.load(OUT/f'terms_{name}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids'])
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            gi = key.reindex(ids.to_numpy()).to_numpy(); assert np.isfinite(gi).all(), (s, int((~np.isfinite(gi)).sum()))
            gi = gi.astype(int)
            for k in ['Ec', 'Es', 'EsC', 'Ep', 'N']: S[s][k + '_n'] = z[k][gi].astype(float)
            S[s]['fmean'] = z['fmean'][gi]


def variants(s, mu=None, nu=None):
    Ec, Es, EsC, Ep, U = s['Ec_n'], s['Es_n'], s['EsC_n'], s['Ep_n'], deficit(s['N_n'])
    v = {'ESB v1.0': minimax(Ec + 0.1*Es), 'N1 ESB_C (compliance steric)': minimax(Ec + 0.1*EsC)}
    if mu is not None: v[f'N2 ESB_P (μ={mu})'] = minimax(Ec + 0.1*Es + mu*Ep)
    if nu is not None: v[f'N3 ESB_U (ν={nu})'] = minimax(Ec + 0.1*Es + nu*U)
    v['term alone: E_st (v1.0 steric)'] = minimax(Es); v['term alone: E_st^C'] = minimax(EsC)
    v['term alone: E_pol'] = minimax(Ep); v['term alone: U'] = minimax(U)
    return v


def boot(fn, grp, level):
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(SEED); out = []
    for _ in range(NB): out.append(fn(np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])))
    out = np.array(out); out = out[np.isfinite(out)]; a = (1 - level)/2
    return float(np.quantile(out, a)), float(np.quantile(out, 1 - a)), float(2*min((out <= 0).mean(), (out >= 0).mean()))


def diff(s, a, b, level):
    y, ion, grp = s['y'], s['ion'], s['grp']
    pt = C25.pooled(a, y, ion) - C25.pooled(b, y, ion)
    lo, hi, p = boot(lambda t: C25.pooled(a, y, ion, t) - C25.pooled(b, y, ion, t), grp, level)
    return pt, lo, hi, p


def analyse():
    S = C25.load_sets(); attach(S); summ = {}
    # consistency: v1.0 rebuilt here vs round 25
    summ['check rho(ESB here, ESB round 25)'] = {k: C25.sp(minimax(S[k]['Ec_n'] + 0.1*S[k]['Es_n']), C25.esb(S[k]['Ec'], S[k]['Es'], 1, 0.1, 'opt'))
                                                 for k in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']}
    dev = S['UMA-dev']; base_dev = minimax(dev['Ec_n'] + 0.1*dev['Es_n'])
    # weight selection on UMA-dev only
    sel = {}
    for nm, mk in [('mu', lambda w: minimax(dev['Ec_n'] + 0.1*dev['Es_n'] + w*dev['Ep_n'])),
                   ('nu', lambda w: minimax(dev['Ec_n'] + 0.1*dev['Es_n'] + w*deficit(dev['N_n'])))]:
        sc = {w: C25.pooled(mk(w), dev['y'], dev['ion']) for w in WEIGHTS}; sel[nm] = max(sc, key=sc.get); summ[f'dev scan {nm}'] = sc
    summ['selected'] = sel; summ['ESB v1.0 dev rho'] = C25.pooled(base_dev, dev['y'], dev['ion'])
    # dev gate
    vd = variants(dev, sel['mu'], sel['nu']); cands = [k for k in vd if k.startswith('N')]; gate = {}
    for k in cands:
        pt, lo, hi, p = diff(dev, vd[k], vd['ESB v1.0'], 0.95); gate[k] = dict(dev_rho=C25.pooled(vd[k], dev['y'], dev['ion']), d=pt, lo95=lo, hi95=hi, passed=bool(lo > 0))
    summ['dev gate'] = gate
    passed = [k for k in cands if gate[k]['passed']]; m = max(len(passed), 1); level = 1 - 0.05/m; summ['m'] = len(passed); summ['level'] = level
    # combination of passing candidates
    def combo(s):
        if len(passed) < 2: return None
        Es = s['EsC_n'] if any(k.startswith('N1') for k in passed) else s['Es_n']; E = s['Ec_n'] + 0.1*Es
        if any(k.startswith('N2') for k in passed): E = E + sel['mu']*s['Ep_n']
        if any(k.startswith('N3') for k in passed): E = E + sel['nu']*deficit(s['N_n'])
        return minimax(E)
    rows, conf = [], []
    for nm in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']:
        s = S[nm]; v = variants(s, sel['mu'], sel['nu']); c = combo(s)
        if c is not None: v['combination of passing candidates'] = c
        for bn, bv in s['base'].items(): v[f'baseline: {bn}'] = bv
        for k, a in v.items():
            r = {'set': nm, 'variant': k, 'rho': C25.pooled(a, s['y'], s['ion']), 'AUC': C25.macro_auc(a, s['y'], s['ion']), 'n': int(np.isfinite(a).sum())}
            if k.startswith('N') or k.startswith('comb'):
                pt, lo, hi, p = diff(s, a, v['ESB v1.0'], level); r.update({'d vs ESB v1.0': pt, 'lo': lo, 'hi': hi, 'p_boot': p})
                bn = list(s['base'])[0]; pt2, lo2, hi2, _ = diff(s, a, s['base'][bn], 0.95)
                r.update({'Δd baseline': bn, 'd vs Δd': pt2, 'lo95 vs Δd': lo2, 'hi95 vs Δd': hi2})
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT/'results.csv', index=False)
    verdict = {}
    for k in passed + (['combination of passing candidates'] if len(passed) >= 2 else []):
        tt = R[(R.variant == k) & R.set.isin(['UMA-final', 'LiTraj', 'Lit'])]
        verdict[k] = {'n_sets_positive': int((tt.lo > 0).sum()), 'n_sets_negative': int((tt.hi < 0).sum()),
                      'supported': bool((tt.lo > 0).sum() >= 2 and (tt.hi < 0).sum() == 0)}
    summ['verdict'] = verdict
    # descriptive: chemistry subgroups and λ landscape under N1
    sub = []
    for nm in ['UMA-final', 'LiTraj', 'Lit']:
        s = S[nm]; v = variants(s, sel['mu'], sel['nu']); t = s['t']
        for lvl in sorted(t.chem.dropna().unique()):
            mm = (t.chem == lvl).to_numpy()
            if mm.sum() < 30: continue
            idx = np.where(mm)[0]
            sub.append({'set': nm, 'chem': lvl, 'n': int(mm.sum()), **{k: C25.pooled(a[idx], s['y'][idx], s['ion'][idx]) for k, a in v.items() if not k.startswith('term')}})
    pd.DataFrame(sub).to_csv(OUT/'chem_subgroups.csv', index=False)
    lam = []
    for nm in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']:
        s = S[nm]
        for L in C25.LAMS:
            for tag, Es in [('E_st (v1.0)', s['Es_n']), ('E_st^C (N1)', s['EsC_n'])]:
                E = Es if np.isinf(L) else s['Ec_n'] + L*Es
                lam.append({'set': nm, 'steric': tag, 'lambda': L, 'rho': C25.pooled(minimax(E), s['y'], s['ion'])})
    Lm = pd.DataFrame(lam); Lm.to_csv(OUT/'lambda_landscape.csv', index=False)
    summ['best lambda'] = {f'{nm} | {tag}': float(g.loc[g.rho.idxmax(), 'lambda']) for (nm, tag), g in Lm.groupby(['set', 'steric'])}
    summ['mean compliance factor f over contracted contacts'] = {nm: float(np.nanmean(S[nm]['fmean'])) for nm in ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float, ensure_ascii=False))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 45)
    print(json.dumps(summ, indent=1, default=float, ensure_ascii=False))
    print(R.round(3).to_string(index=False)); print(pd.DataFrame(sub).round(3).to_string(index=False))


if __name__ == '__main__':
    features() if sys.argv[1] == 'features' else analyse()
