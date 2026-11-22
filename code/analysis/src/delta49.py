"""Round 49: within-family Δd vs ESB on the 159 USMNet records (pre-registered: experiments/delta49/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/delta49.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/delta49.py report
"""
import json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import dd_fast, dope37 as D7

ROOT = D7.ROOT; OUT = ROOT/'experiments/delta49'; RUNS = OUT/'runs'; T38 = ROOT/'experiments/twoscale38/table.csv'
T48 = ROOT/'experiments/bottleneck48/table.csv'


def one(a):
    mid, name = a; f = RUNS/f'{mid}.json'
    if f.exists(): return
    from pymatgen.io.cif import CifWriter
    t0 = time.time(); rec = {'mid': mid}
    try:
        cif = OUT/'cif'/f'{mid}.cif'; CifWriter(D7.load(name)).write_file(str(cif))
        r = dd_fast.run(str(cif), 'Li'); dp = {int(k): v for k, v in r['dim_path'].items()}
        rec.update(dd_3D=dp.get(3), dd_2D=dp.get(2), dd_1D=dp.get(1), status49=r['status'], n_unique_paths=r['n_unique_paths'])
    except Exception as ex: rec['status49'] = 'error: ' + repr(ex)
    rec['seconds49'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    T = pd.read_csv(T38); J = [(r.mid, str(r.name)) for r in T.itertuples()]
    with Pool(w, maxtasksperchild=5) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 20 == 0: print(k, '/', len(J), time.strftime('%H:%M:%S'), flush=True)


def report():
    import twoscale38 as TS
    T = pd.read_csv(T48); R = pd.DataFrame([json.loads(p.read_text()) for p in RUNS.glob('*.json')]); D = T.merge(R, on='mid', how='left')
    out = {'n': len(D), 'errors': int((~D.status49.eq('ok')).sum()), 'n dd_3D non-percolating/missing': int(D.dd_3D.isna().sum()),
           'median seconds': float(D.seconds49.median())}
    D['DD'] = TS.fin(D.dd_3D)
    for c in ('ESB', 'ESB_steric', 'ESB_elec'): D[c] = TS.fin(D[c])
    D['vol'] = D.vol_per_anion; li = (-D.neg_lipa).to_numpy()
    g = D.group.to_numpy(); fam = [np.where(g == k)[0] for k in np.unique(g)]; fam = [i for i in fam if len(i) >= 2]
    def rows(col, target=None, mask_fn=None, ref=None):
        r = []
        for f_i, idx in enumerate(fam):
            i, j = np.triu_indices(len(idx), 1); p, q = idx[i], idx[j]
            if mask_fn is not None: m = mask_fn(p, q); p, q = p[m], q[m]
            if not len(p): continue
            x = D[col].to_numpy(float)
            if ref is not None:          # direction agreement with `ref`: both finite, ref differs
                e = D[ref].to_numpy(float); m = np.isfinite(x[p]) & np.isfinite(x[q]) & np.isfinite(e[p]) & np.isfinite(e[q]) & (e[p] != e[q])
                if not m.any(): continue
                dx, de = x[p][m] - x[q][m], e[p][m] - e[q][m]; K = np.where(dx == 0, 0.5, (np.sign(dx) == np.sign(de)).astype(float))
                r.append((f_i, K.mean(), int(m.sum()))); continue
            y = D[target].to_numpy(float); K, v = TS.conc(x[p], x[q], y[p], y[q])
            if v.any(): r.append((f_i, K[v].mean(), int(v.sum())))
        return r
    def C(r, w=None):
        if not r: return np.nan
        w = np.ones(len(fam)) if w is None else w; den = sum(w[f] for f, _, _ in r); return sum(w[f]*k for f, k, _ in r)/den if den > 0 else np.nan
    rng = np.random.default_rng(65490); W = [np.bincount(rng.integers(0, len(fam), len(fam)), minlength=len(fam)).astype(float) for _ in range(2000)]
    ci = lambda f: [float(np.nanpercentile([f(w) for w in W], 2.5)), float(np.nanpercentile([f(w) for w in W], 97.5))]
    r0 = {c: rows(c, 'logsig') for c in ('ESB', 'DD', 'ESB_steric', 'ESB_elec', 'BVSE', 'neg_vol')}
    out['C0 within-family (logsig)'] = {c: {'C0': C(r), '95%': ci(lambda w, r=r: C(r, w)), 'n families': len(r), 'n pairs': sum(n for _, _, n in r)} for c, r in r0.items()}
    rA = rows('DD', ref='ESB'); out['A(DD, ESB)'] = {'A': C(rA), '95%': ci(lambda w: C(rA, w)), 'n pairs': sum(n for _, _, n in rA)}
    d = {'est': C(r0['ESB']) - C(r0['DD']), '95%': ci(lambda w: C(r0['ESB'], w) - C(r0['DD'], w))}; out['C0(ESB) - C0(DD)'] = d
    out['VERDICT DD equivalent to ESB within family'] = bool(C(r0['DD']) >= C(r0['ESB']) - 0.05 and out['A(DD, ESB)']['A'] >= 0.80)
    out['VERDICT ESB better than DD within family'] = bool(d['est'] >= 0.05 and d['95%'][0] > 0)
    rs = rows('DD', ref='ESB_steric'); out['secondary A(DD, ESB_steric)'] = C(rs)
    out['secondary C_vol (lower descriptor <-> larger volume)'] = {c: C(rows(c, 'vol')) for c in ('DD', 'ESB')}
    for nm, fn in (('different Li content', lambda p, q: np.abs(li[p] - li[q]) > 1e-6), ('same Li content', lambda p, q: np.abs(li[p] - li[q]) <= 1e-6)):
        out[f'secondary C0 on pairs with {nm}'] = {c: C(rows(c, 'logsig', fn)) for c in ('ESB', 'DD')}
    big = max(fam, key=len); out['secondary largest family'] = {'group': str(D.group.iloc[big[0]]), 'n': len(big)}
    i, j = np.triu_indices(len(big), 1); y = D.logsig.to_numpy(float)
    for c in ('ESB', 'DD', 'ESB_steric', 'neg_vol'):
        x = D[c].to_numpy(float); K, v = TS.conc(x[big[i]], x[big[j]], y[big[i]], y[big[j]]); out['secondary largest family'][c] = float(K[v].mean())
    x, e = D.DD.to_numpy(float)[big], D.ESB.to_numpy(float)[big]; m = np.isfinite(x[i]) & np.isfinite(x[j]) & (e[i] != e[j])
    out['secondary largest family']['A(DD, ESB)'] = float(np.where(x[i][m] == x[j][m], .5, np.sign(x[i][m] - x[j][m]) == np.sign(e[i][m] - e[j][m])).mean())
    out['descriptive Spearman (all) DD vs ESB'] = float(D[['DD', 'ESB']].replace(np.inf, np.nan).corr('spearman').iloc[0, 1])
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); D.to_csv(OUT/'table.csv', index=False); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'run': lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 6), 'report': report}[sys.argv[1]]()
