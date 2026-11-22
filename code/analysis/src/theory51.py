"""Round 51 (pre-registered: experiments/theory51/protocol.md): tests of 'steric term = harmonic Li-X bond compression'.
P1 window multiplicity m = sum C^2 / C_max^2 at the ESB v1.0 TS; P2 stiffness scaling |z|/r_ref^2 for anion contacts.
  experiments/feature_venv/bin/python -W ignore -m src.theory51 features
  experiments/feature_venv/bin/python -W ignore -m src.theory51 analyse
"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata

from .common import ROOT
from .c2_fast import NSLICE
from .novel26 import uma_geom, litraj_geom, lit_geom, minimax, NO
from . import components25 as C25

OUT = ROOT/'experiments/theory51'; NB, SEED = 2000, 65510; NAMES = ['Ec', 'Es', 'EsA', 'EsAz', 'S4', 'Cmax']


def terms(pts, cart, el, rref, q, cat, qm, mob, x0, x1):
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    Ec = qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1)
    C = np.clip(rref[ok][None] - D[:, ok], 0, None); an = ~cat[ok]
    Es = (C**2).sum(1); EsA = (C[:, an]**2).sum(1)
    wa = np.abs(q[ok][an])/rref[ok][an]**2; EsAz = (wa[None]*C[:, an]**2).sum(1)
    S4 = (C**4).sum(1); Cmax = C.max(1) if C.shape[1] else np.zeros(len(pts))
    return [a.astype(np.float32) for a in (Ec, Es, EsA, EsAz, S4, Cmax)] + [float(wa.mean()) if len(wa) else np.nan]


def job(a):
    kind, key, args = a
    try: return (key, terms(*{'uma': uma_geom, 'litraj': litraj_geom, 'lit': lit_geom}[kind](*args)))
    except Exception as ex: return (key, repr(ex))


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
        arr = {nm: np.stack([r[1][i] for r in ok]) for i, nm in enumerate(NAMES)}
        np.savez_compressed(OUT/f'terms_{name}.npz', ids=np.array([r[0] for r in ok]), wmean=np.array([r[1][6] for r in ok]), **arr)
        g = np.load(ROOT/f'experiments/novel26/terms_{name}.npz'); key = pd.Series(range(len(g['ids'])), index=g['ids'])
        gi = key.reindex([r[0] for r in ok]).to_numpy(); m = np.isfinite(gi); gi = gi[m].astype(int)
        rel = lambda a, b: float(np.nanmax(np.abs(a - b)/(np.abs(b) + 1e-6)))
        print(name, 'ok', len(ok), 'errors', len(bad), bad[:2], '| matched', int(m.sum()),
              '| max rel diff vs round 26: Ec', rel(arr['Ec'][m], g['Ec'][gi]), 'Es', rel(arr['Es'][m], g['Es'][gi]), flush=True)


def attach(S):
    for name, sets in [('uma', ['UMA-dev', 'UMA-final']), ('litraj', ['LiTraj']), ('lit', ['Lit'])]:
        z = np.load(OUT/f'terms_{name}.npz'); key = pd.Series(range(len(z['ids'])), index=z['ids'])
        for s in sets:
            t = S[s]['t']
            ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if name == 'uma' else (t.edge_id if name == 'litraj' else t.jid.astype(str))
            gi = key.reindex(ids.to_numpy()).to_numpy(); assert np.isfinite(gi).all(), (s, int((~np.isfinite(gi)).sum())); gi = gi.astype(int)
            for k in NAMES: S[s][k + '_t'] = z[k][gi].astype(float)
            S[s]['wmean_t'] = z['wmean'][gi]


def ts_quantities(s):
    E = s['Ec_t'] + 0.1*s['Es_t']; n = len(E); g = E[:, 2:].reshape(n, NSLICE, NO)
    st = g.min(2).argmax(1); kt = g.argmin(2)[np.arange(n), st]; ix = 2 + st*NO + kt; r = np.arange(n)
    S2, S4, Cm = s['Es_t'][r, ix], s['S4_t'][r, ix], s['Cmax_t'][r, ix]
    m = np.where(Cm > 0, S2/np.where(Cm > 0, Cm, 1)**2, 0.0); ne = np.where(S4 > 0, S2**2/np.where(S4 > 0, S4, 1), 0.0)
    return {'Cmax': Cm, 'm': m, 'n_eff': ne, 'S2': S2}


def partial(y, a, c):
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(c)
    if m.sum() < 8: return np.nan, 0
    ry, ra, rc = rankdata(y[m]), rankdata(a[m]), rankdata(c[m]); X = np.column_stack([np.ones(m.sum()), rc])
    R = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]; u, v = R(ry), R(ra)
    if u.std() == 0 or v.std() == 0: return np.nan, 0
    return float(np.corrcoef(u, v)[0, 1]), int(m.sum())


def pooled_partial(y, a, c, ion, idx=None):
    if idx is not None: y, a, c, ion = y[idx], a[idx], c[idx], ion[idx]
    r = [partial(y[ion == i], a[ion == i], c[ion == i]) for i in np.unique(ion)]; r = [(p, n) for p, n in r if np.isfinite(p)]
    return sum(p*n for p, n in r)/sum(n for _, n in r) if r else np.nan


def boot(fn, grp):
    ug = np.unique(grp); ix = {u: np.where(grp == u)[0] for u in ug}; rng = np.random.default_rng(SEED); out = []
    for _ in range(NB): out.append(fn(np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])))
    out = np.array(out, float); out = out[np.isfinite(out)]; return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def analyse():
    S = C25.load_sets(); attach(S); out = {}; sets = ['UMA-dev', 'UMA-final', 'LiTraj', 'Lit']
    out['check rho(v1.0 rebuilt) vs round 25'] = {k: C25.sp(minimax(S[k]['Ec_t'] + 0.1*S[k]['Es_t']), C25.esb(S[k]['Ec'], S[k]['Es'], 1, 0.1, 'opt')) for k in sets}
    # ---- P1 window multiplicity
    P1 = {}
    for nm in sets:
        s = S[nm]; q = ts_quantities(s); y, ion, grp = s['y'], s['ion'], s['grp']; s['ts'] = q
        r = {'n': len(y), 'median m': float(np.median(q['m'])), 'IQR m': [float(np.percentile(q['m'], 25)), float(np.percentile(q['m'], 75))],
             'fraction with no contraction at TS': float((q['Cmax'] == 0).mean())}
        for tag, a in (('m', q['m']), ('n_eff (secondary)', q['n_eff']), ('sum C^2 (secondary)', q['S2'])):
            r[f'partial rho(y, {tag} | Cmax)'] = {'est': pooled_partial(y, a, q['Cmax'], ion), '95%': boot(lambda t, a=a: pooled_partial(y, a, q['Cmax'], ion, t), grp)}
        r['rho(y, Cmax) alone'] = C25.pooled(q['Cmax'], y, ion); r['rho(y, m) alone'] = C25.pooled(q['m'], y, ion)
        P1[nm] = r
    tests = ['UMA-final', 'LiTraj', 'Lit']; ci = [P1[k]['partial rho(y, m | Cmax)']['95%'] for k in tests]
    P1['VERDICT P1 supported (>=2 of 3 test sets lo>0, none hi<0)'] = bool(sum(c[0] > 0 for c in ci) >= 2 and not any(c[1] < 0 for c in ci))
    out['P1 window multiplicity'] = P1
    # ---- P2 stiffness scaling
    W0 = float(np.nanmean(S['UMA-dev']['wmean_t'])); out['P2 W0 (UMA-dev, label-free)'] = W0
    def esbz(s): return minimax(s['Ec_t'] + 0.1*(s['EsAz_t']/W0 + (s['Es_t'] - s['EsA_t'])))
    def esba(s): return minimax(s['Ec_t'] + 0.1*s['EsA_t'])
    P2 = {}
    for nm in sets:
        s = S[nm]; y, ion, grp = s['y'], s['ion'], s['grp']; v10 = minimax(s['Ec_t'] + 0.1*s['Es_t']); z = esbz(s); a = esba(s)
        r = {'rho ESB v1.0': C25.pooled(v10, y, ion), 'rho ESB_Z': C25.pooled(z, y, ion), 'rho ESB_A (descriptive, anion-only steric)': C25.pooled(a, y, ion),
             'd(ESB_Z - v1.0)': C25.pooled(z, y, ion) - C25.pooled(v10, y, ion),
             'd 95%': boot(lambda t: C25.pooled(z, y, ion, t) - C25.pooled(v10, y, ion, t), grp),
             'd(ESB_A - v1.0)': C25.pooled(a, y, ion) - C25.pooled(v10, y, ion)}
        bn = list(s['base'])[0]; r[f'rho baseline {bn}'] = C25.pooled(s['base'][bn], y, ion)
        t = s['t']
        if 'chem' in t:
            sub = {}
            for c in sorted(t.chem.dropna().unique()):
                mm = np.where((t.chem == c).to_numpy())[0]
                if len(mm) >= 30: sub[c] = {'n': len(mm), 'v1.0': C25.pooled(v10, y, ion, mm), 'ESB_Z': C25.pooled(z, y, ion, mm),
                                            'mean anion weight w/W0': float(np.nanmean(s['wmean_t'][mm])/W0)}
            r['chem subgroups'] = sub
        P2[nm] = r
    gate = P2['UMA-dev']['d 95%'][0] > 0; P2['dev gate passed'] = bool(gate)
    ci2 = [P2[k]['d 95%'] for k in tests]
    P2['VERDICT P2 supported'] = bool(gate and sum(c[0] > 0 for c in ci2) >= 2 and not any(c[1] < 0 for c in ci2))
    out['P2 stiffness scaling'] = P2
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float, ensure_ascii=False)); print(json.dumps(out, indent=1, default=float, ensure_ascii=False))


if __name__ == '__main__':
    features() if sys.argv[1] == 'features' else analyse()
