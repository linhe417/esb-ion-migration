"""Round 39: barrier-distribution percolation in disordered materials (pre-registered: experiments/disorder39/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/disorder39.py survey
  experiments/dd_venv/bin/python -I -W ignore src/disorder39.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/disorder39.py report
Mixed framework sites are found from geometry only: non-Li atoms are grouped by class (anion / framework cation) and a
class-collapsed environment fingerprint (sorted distances to the nearest anions and cations, Li ignored); a group that holds
more than one element is a mixed site. Re-decorations permute the elements within each mixed group (Li fixed).
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pymatgen.core import Structure
import dope37 as D7
from s4_struct_run import c2_structure, ANIONS

ROOT = D7.ROOT; OUT = ROOT/'experiments/disorder39'; RUNS = OUT/'runs'; MAN = ROOT/'experiments/usm_md34/manifest.json'
K, SEED0, NNB, RND = 8, 65200, 6, 0.1


def mixed_groups(s):
    el = np.array([x.specie.symbol for x in s]); fw = np.where(el != 'Li')[0]; an = np.array([e in ANIONS for e in el])
    ci, pj, _, d = s.get_neighbor_list(6.0); fp = {}
    for i in fw:
        m = (ci == i) & (el[pj] != 'Li'); dd, aa = d[m], an[pj[m]]
        f = (bool(an[i]), tuple(np.round(np.sort(dd[aa])[:NNB]/RND)*RND), tuple(np.round(np.sort(dd[~aa])[:NNB]/RND)*RND))
        fp.setdefault(f, []).append(int(i))
    return [g for g in fp.values() if len(set(el[g])) > 1], el


def survey():
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for r in json.loads(MAN.read_text()):
        s = D7.load(r['name']); G, el = mixed_groups(s)
        rows.append({'mid': r['mid'], 'name': r['name'], 'n_atoms': len(s), 'n_mixed_groups': len(G), 'n_mixed_atoms': int(sum(len(g) for g in G)),
                     'mixed': '; '.join(sorted({'/'.join(sorted(set(el[g]))) for g in G}))})
    D = pd.DataFrame(rows); D.to_csv(OUT/'survey.csv', index=False)
    print('records', len(D), 'with mixed framework sites', int((D.n_mixed_groups > 0).sum())); print(D[D.n_mixed_groups > 0].mixed.value_counts().head(25).to_string())


def decorations(s, seed):
    G, el = mixed_groups(s); rng = np.random.default_rng(seed); sp = el.copy()
    for g in G: sp[g] = rng.permutation(el[g])
    return Structure(s.lattice, list(sp), s.frac_coords)


def one(a):
    r, k = a; f = RUNS/f"{r['mid']}_{k}.json"
    if f.exists(): return
    t0 = time.time(); rec = {'mid': r['mid'], 'k': k}
    try:
        s = D7.load(r['name']); v = s if k == 0 else decorations(s, SEED0 + k)
        rec['n_changed'] = int(sum(a.specie.symbol != b.specie.symbol for a, b in zip(s, v))); rec['ESB'] = c2_structure(v, 'Li', D7.CUT)['C2_3D']; rec['status'] = 'ok'
    except Exception as ex: rec['status'] = 'error: ' + repr(ex)
    rec['seconds'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    RUNS.mkdir(parents=True, exist_ok=True); S = pd.read_csv(OUT/'survey.csv'); dis = set(S[S.n_mixed_groups > 0].mid)
    J = [(r, k) for r in json.loads(MAN.read_text()) if r['mid'] in dis for k in range(1, K + 1)]
    with Pool(w, maxtasksperchild=10) as p:
        for n, _ in enumerate(p.imap_unordered(one, J), 1):
            if n % 50 == 0: print(n, '/', len(J), time.strftime('%H:%M:%S'), flush=True)


if __name__ == '__main__' and sys.argv[1] != 'report':
    {'survey': survey, 'run': lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)}[sys.argv[1]]()


def report():
    from scipy.stats import rankdata
    srho = D7.srho; S = pd.read_csv(OUT/'survey.csv'); M = pd.DataFrame(json.loads(MAN.read_text())); bf = json.loads((ROOT/'experiments/usm_md34/bvse_formal.json').read_text())
    M['BVSE'] = pd.to_numeric(pd.Series([bf.get(m, {}).get('E_3D') for m in M.mid]), errors='coerce')
    R = pd.DataFrame([json.loads(p.read_text()) for p in RUNS.glob('*.json')]); err = R[~R.status.eq('ok')]
    D = M[M.mid.isin(S[S.n_mixed_groups > 0].mid) & M.BVSE.notna()].copy().reset_index(drop=True)
    E = np.full((len(D), K + 1), np.inf); bad = set(err.mid)
    for i, r in D.iterrows():
        E[i, 0] = r.ESB_3D if r.ESB_3D is not None and np.isfinite(r.ESB_3D) else np.inf
        for _, q in R[R.mid == r.mid].iterrows():
            if q.status == 'ok': E[i, int(q.k)] = q.ESB if q.ESB is not None and np.isfinite(q.ESB) else np.inf
    keep = ~D.mid.isin(bad).to_numpy() & (np.array([(R.mid == m).sum() for m in D.mid]) == K); D, E = D[keep].reset_index(drop=True), E[keep]
    D['orig'], D['med'], D['min'] = E[:, 0], np.median(E, 1), E.min(1)
    D['spread'] = [np.std(v[np.isfinite(v)]) if np.isfinite(v).sum() >= 2 else np.nan for v in E]
    y = D.logsig.to_numpy(); out = {'n disordered records used': len(D), 'n families': int(D.group.nunique()), 'errors': len(err), 'records dropped (errors/incomplete)': int((~keep).sum())}
    rho = {c: srho(-D[c].to_numpy(), y) for c in ('orig', 'med', 'min', 'BVSE')}; out['rho (cross-family, disordered)'] = rho
    d1, d2 = rho['min'] - rho['med'], rho['min'] - rho['orig']
    g = D.group.to_numpy(); u = np.unique(g); idx = {k: np.where(g == k)[0] for k in u}; rng = np.random.default_rng(65210); b1, b2, b3 = [], [], []
    for _ in range(2000):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); yy = y[i]
        rm, rd, ro, rb = (srho(-D[c].to_numpy()[i], yy) for c in ('min', 'med', 'orig', 'BVSE')); b1.append(rm - rd); b2.append(rm - ro); b3.append(rm - rb)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out['T1 d1 = rho(min) - rho(med)'] = {'est': d1, '95%': ci(b1)}; out['T1 d2 = rho(min) - rho(orig)'] = {'est': d2, '95%': ci(b2)}
    out['ref rho(min) - rho(BVSE)'] = {'est': rho['min'] - rho['BVSE'], '95%': ci(b3)}
    out['T1 SIGNAL (d1>=0.05 and d2>=0.05)'] = bool(d1 >= 0.05 and d2 >= 0.05)
    T = D[np.isfinite(D.spread) & np.isfinite(D.med)]
    def resid(a, b):
        a, b = rankdata(a), rankdata(b); X = np.column_stack([np.ones(len(b)), b]); return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    pr = float(np.corrcoef(resid(T.spread, T.med), resid(T.logsig, T.med))[0, 1]) if len(T) > 5 else np.nan
    out['T2 partial rho(spread, logsig | med)'] = {'est': pr, 'n': len(T), 'support (>=0.10)': bool(pr >= 0.10)}
    import twoscale38 as TS                                                 # within-family concordance on disordered families
    w = {}
    for c in ('orig', 'med', 'min', 'BVSE'):
        cs = []
        for _, d in D.groupby('group'):
            if len(d) < 2: continue
            i, j = np.triu_indices(len(d), 1); x, yy = d[c].to_numpy(float), d.logsig.to_numpy(); Kc, v = TS.conc(x[i], x[j], yy[i], yy[j])
            if v.any(): cs.append(Kc[v].mean())
        w[c] = (float(np.mean(cs)) if cs else None, len(cs))
    out['within-family concordance (C0, n families)'] = w
    out['median spread / median |min-med|'] = [float(np.nanmedian(D.spread)), float(np.median(np.abs(D['min'] - D.med)[np.isfinite(D['min'] - D.med)]))]
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); D.to_csv(OUT/'table.csv', index=False); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__' and sys.argv[1] == 'report': report()
