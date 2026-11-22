"""Round 48: can bottleneck geometry explain ESB's within-family advantage? (pre-registered: experiments/bottleneck48/protocol.md)
  experiments/dd_venv/bin/python -I -W ignore src/bottleneck48.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/bottleneck48.py report
"""
import json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.special import erfc
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.core import Element
import dd_fast, dope37 as D7
from dope37b import shannon
from c2_fast import c2_path, percolation_threshold, _offsets, NSLICE, RADII, LOCAL, LAM, RHO
from s4_struct_run import ANIONS, Q_ION, MAXHOP

ROOT = D7.ROOT; OUT = ROOT/'experiments/bottleneck48'; RUNS = OUT/'runs'; T38 = ROOT/'experiments/twoscale38/table.csv'


def radius(e, ox, log):
    r = shannon(e, ox)
    if r is None: r = float(Element(e).average_ionic_radius); log.append(f'{e}{ox:+g}')
    return r


def hop_terms(cart, elem, q, cation, rad, gcart, gan, gcat, grad, x0, x1, q_m, cutoff):
    """ESB parts (cloud without the two end Li; identical to c2_fast.c2_path) + geometry (framework cloud, all Li removed)."""
    H = x1 - x0; L = float(np.linalg.norm(H)); u = H/L; mid = 0.5*(x0 + x1)
    keep = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + RADII[-1] + LOCAL
    c, el, qq, cat = cart[keep], elem[keep], q[keep], cation[keep]
    d0 = np.linalg.norm(c - x0, axis=1); d1 = np.linalg.norm(c - x1, axis=1); rref = np.full(len(c), np.nan)
    for e in set(el):
        co = cutoff.get(e)
        if co is None or not np.isfinite(co): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= co], d1[m][d1[m] <= co]])
        if len(v): rref[m] = v.mean()
    ok = np.isfinite(rref)
    off = _offsets(u); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
    D = np.maximum(np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=-1), 1e-3)
    Ec = q_m*(qq[cat][None, :]*erfc(D[:, cat]/RHO)/D[:, cat]).sum(1)
    Es = LAM*(np.clip(rref[ok][None, :] - D[:, ok], 0, None)**2).sum(1)
    bar = lambda E: float(E[2:].reshape(NSLICE, len(off)).min(1).max() - (E[0] + E[1])/2)
    out = {'tot': bar(Ec + Es), 'elec': bar(Ec), 'steric': bar(Es), 'L': L}
    # geometry: framework only
    gk = np.linalg.norm(gcart - mid, axis=1) <= 0.5*L + RADII[-1] + LOCAL
    gc, ga, gt, gr = gcart[gk], gan[gk], gcat[gk], grad[gk]
    P = pts[2:]; G = np.linalg.norm(P[:, None, :] - gc[None, :, :], axis=-1)
    fa = (G[:, ga] - gr[ga][None]).min(1); fc = (G[:, gt] - gr[gt][None]).min(1) if gt.any() else np.full(len(P), np.inf)
    for tag, f in (('h1', fa), ('h2', np.minimum(fa, fc))):
        g = f.reshape(NSLICE, len(off)); out[tag] = float(g.max(1).min())
    g = fa.reshape(NSLICE, len(off)); s_ = int(np.argmin(g.max(1))); k_ = int(np.argmax(g[s_])); x = P[s_*len(off) + k_]
    A = gc[ga][np.argsort(np.linalg.norm(gc[ga] - x, axis=1))[:3]]; out['area'] = float(0.5*np.linalg.norm(np.cross(A[1] - A[0], A[2] - A[0])))
    return out


def structure(s, ion, cut):
    ox = dd_fast._oxidation_dict_fast(s.composition); log = []
    el = np.array([site.specie.symbol for site in s]); q = np.array([ox.get(e, 0.0) for e in el])
    cat = np.array([e not in ANIONS for e in el]); M = s.lattice.matrix; F = s.frac_coords
    rad = np.array([radius(e, ox.get(e, 0.0), log) if e != ion else np.nan for e in el])
    mob = [i for i, e in enumerate(el) if e == ion]; idx = {i: n for n, i in enumerate(mob)}
    try: orb = list(SpacegroupAnalyzer(s, symprec=0.01).get_symmetry_dataset().equivalent_atoms)
    except Exception: orb = list(range(len(s)))
    pairs = {}
    for i in mob:
        for nb in s.get_neighbors(s[i], MAXHOP):
            j = nb.index
            if el[j] != ion: continue
            img = tuple(int(round(x)) for x in nb.image)
            if (j, img) == (i, (0, 0, 0)): continue
            key = (i, j, img) if (i, j) < (j, i) or (i == j and img > tuple(-x for x in img)) else (j, i, tuple(-x for x in img))
            pairs[key] = float(nb.nn_distance)
    sp = [abs(np.linalg.det(M))/np.linalg.norm(np.cross(M[(a+1) % 3], M[(a+2) % 3])) for a in range(3)]
    reach = MAXHOP/2 + 1.5 + 6.5 + 1.0; n = [int(math.ceil(reach/x)) + 1 for x in sp]
    shifts = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    cloud = ((F[None] + shifts[:, None]).reshape(-1, 3)) @ M
    atom_of = np.tile(np.arange(len(s)), len(shifts)); shift_of = np.repeat(shifts, len(s), axis=0)
    elc, qc, catc, radc = np.tile(el, len(shifts)), np.tile(q, len(shifts)), np.tile(cat, len(shifts)), np.tile(rad, len(shifts))
    fw = elc != ion; gcart, gan, gcat, grad = cloud[fw], ~catc[fw], catc[fw], radc[fw]
    groups, vals = {}, {}
    for (i, j, img), d in pairs.items():
        x0 = F[i] @ M; x1 = (F[j] + np.array(img)) @ M; mid = 0.5*(x0 + x1)
        dm = np.sort(np.linalg.norm(cloud - mid, axis=1))
        fp = (tuple(sorted((orb[i], orb[j]))), round(d, 3), tuple(np.round(dm[2:8], 2)))
        if fp in groups: vals[(i, j, img)] = vals[groups[fp]]; continue
        drop = ((atom_of == i) & np.all(shift_of == 0, axis=1)) | ((atom_of == j) & np.all(shift_of == np.array(img), axis=1))
        vals[(i, j, img)] = hop_terms(cloud[~drop], elc[~drop], qc[~drop], catc[~drop], radc[~drop], gcart, gan, gcat, grad, x0, x1, Q_ION[ion], cut)
        groups[fp] = (i, j, img)
    edges = [(idx[i], idx[j], img) for (i, j, img) in vals]; V = list(vals.values())
    th = lambda key, sgn=1.0: percolation_threshold(len(mob), edges, np.array([sgn*v[key] for v in V])) if V else np.nan
    rec = {'ESB_tot': th('tot'), 'ESB_elec': th('elec'), 'ESB_steric': th('steric'), 'G1': th('h1', -1.0), 'G2': th('h2', -1.0), 'G3': th('area', -1.0),
           'n_hops': len(V), 'radius_fallbacks': sorted(set(log))}
    # spot check: first unique hop reproduces c2_fast.c2_path exactly
    if V:
        (i, j, img) = next(iter(groups.values())); x0 = F[i] @ M; x1 = (F[j] + np.array(img)) @ M
        drop = ((atom_of == i) & np.all(shift_of == 0, axis=1)) | ((atom_of == j) & np.all(shift_of == np.array(img), axis=1))
        rec['check_hop_diff'] = abs(c2_path(cloud[~drop], elc[~drop], qc[~drop], catc[~drop], x0, x1, Q_ION[ion], cut)[0] - vals[(i, j, img)]['tot'])
    return rec


def one(a):
    mid, name = a; f = RUNS/f'{mid}.json'
    if f.exists(): return
    t0 = time.time(); rec = {'mid': mid}
    try: rec.update(structure(D7.load(name), 'Li', D7.CUT)); rec['status48'] = 'ok'
    except Exception as ex: rec['status48'] = 'error: ' + repr(ex)
    rec['seconds48'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    RUNS.mkdir(parents=True, exist_ok=True); T = pd.read_csv(T38); J = [(r.mid, str(r.name)) for r in T.itertuples()]
    with Pool(w, maxtasksperchild=10) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 20 == 0: print(k, '/', len(J), time.strftime('%H:%M:%S'), flush=True)


def report():
    import twoscale38 as TS
    T = pd.read_csv(T38); R = pd.DataFrame([json.loads(p.read_text()) for p in RUNS.glob('*.json')]); D = T.merge(R, on='mid', how='left')
    out = {'n': len(D), 'errors': int((~D.status48.eq('ok')).sum()),
           'radius fallbacks used': sorted({x for v in D.radius_fallbacks.dropna() for x in v})}
    a, b = TS.fin(D.ESB_tot), TS.fin(D.C2_0); fa = np.isfinite(a) & np.isfinite(b)
    out['check max |ESB_tot - C2_0|'] = float(np.max(np.abs(a[fa] - b[fa]))); out['check finiteness mismatches'] = int((np.isfinite(a) != np.isfinite(b)).sum())
    out['check max per-structure hop diff vs c2_path'] = float(np.nanmax(D.check_hop_diff))
    Q = ['G1', 'G2', 'G3', 'ESB_elec', 'ESB_steric']
    for c in ['ESB'] + Q: D[c] = TS.fin(D[c])
    D['vol'] = D.vol_per_anion; li = (-D.neg_lipa).to_numpy()
    g = D.group.to_numpy(); fam = [np.where(g == k)[0] for k in np.unique(g)]; fam = [i for i in fam if len(i) >= 2]
    def rows(col, target, mask_fn=None, agree=False):
        r = []
        for f_i, idx in enumerate(fam):
            i, j = np.triu_indices(len(idx), 1); p, q_ = idx[i], idx[j]
            if mask_fn is not None: m = mask_fn(p, q_); p, q_ = p[m], q_[m]
            if not len(p): continue
            x = D[col].to_numpy(float)
            if agree:            # direction agreement with ESB: both finite, ESB differs
                e = D.ESB.to_numpy(float); m = np.isfinite(x[p]) & np.isfinite(x[q_]) & np.isfinite(e[p]) & np.isfinite(e[q_]) & (e[p] != e[q_])
                if not m.any(): continue
                dx, de = x[p][m] - x[q_][m], e[p][m] - e[q_][m]; K = np.where(dx == 0, 0.5, (np.sign(dx) == np.sign(de)).astype(float))
                r.append((f_i, K.mean(), int(m.sum()))); continue
            y = D[target].to_numpy(float); K, v = TS.conc(x[p], x[q_], y[p], y[q_])
            if v.any(): r.append((f_i, K[v].mean(), int(v.sum())))
        return r
    def C(r, w=None):
        if not r: return np.nan
        w = np.ones(len(fam)) if w is None else w; den = sum(w[f] for f, _, _ in r); return sum(w[f]*k for f, k, _ in r)/den if den > 0 else np.nan
    rng = np.random.default_rng(65480); W = [np.bincount(rng.integers(0, len(fam), len(fam)), minlength=len(fam)).astype(float) for _ in range(2000)]
    ci = lambda f: [float(np.nanpercentile([f(w) for w in W], 2.5)), float(np.nanpercentile([f(w) for w in W], 97.5))]
    r0 = {c: rows(c, 'logsig') for c in ['ESB', 'BVSE', 'neg_vol'] + Q}; rA = {c: rows(c, None, agree=True) for c in Q}
    out['C0 within-family (logsig)'] = {c: {'C0': C(r), '95%': ci(lambda w, r=r: C(r, w)), 'n families': len(r), 'n pairs': sum(n for _, _, n in r)} for c, r in r0.items()}
    out['A direction agreement with ESB'] = {c: {'A': C(r), '95%': ci(lambda w, r=r: C(r, w)), 'n pairs': sum(n for _, _, n in r)} for c, r in rA.items()}
    ce = C(r0['ESB']); v = {}
    for c in ('G1', 'G2', 'G3'):
        c0 = out['C0 within-family (logsig)'][c]; A = out['A direction agreement with ESB'][c]['A']
        v[c] = {'explains ESB (C0 >= C0_ESB - 0.05 and A >= 0.80)': bool(c0['C0'] >= ce - 0.05 and A >= 0.80),
                'predictive on its own (C0 95% lower > 0.5)': bool(c0['95%'][0] > 0.5)}
    out['VERDICTS'] = v
    rv = {c: rows(c, 'vol') for c in ['ESB'] + Q}
    out['secondary C_vol (lower descriptor <-> larger volume)'] = {c: C(r) for c, r in rv.items()}
    for nm, fn in (('different Li content', lambda p, q_: np.abs(li[p] - li[q_]) > 1e-6), ('same Li content', lambda p, q_: np.abs(li[p] - li[q_]) <= 1e-6)):
        out[f'secondary C0 on pairs with {nm}'] = {c: (C(rows(c, 'logsig', fn)), sum(n for _, _, n in rows(c, 'logsig', fn))) for c in ['ESB', 'neg_vol'] + Q}
    big = max(fam, key=len); Db = D.iloc[big]; out['secondary largest family'] = {'group': str(Db.group.iloc[0]), 'n': len(big), 'chem': str(Db.chem.value_counts().index[0])}
    for c in ['ESB', 'BVSE', 'neg_vol'] + Q:
        i, j = np.triu_indices(len(big), 1); x = D[c].to_numpy(float); y = D.logsig.to_numpy(float); K, vv = TS.conc(x[big[i]], x[big[j]], y[big[i]], y[big[j]])
        out['secondary largest family'][c] = float(K[vv].mean())
    out['descriptive Spearman (all 159) with ESB'] = {c: float(D[[c, 'ESB']].replace(np.inf, np.nan).corr('spearman').iloc[0, 1]) for c in Q}
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); D.to_csv(OUT/'table.csv', index=False); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'run': lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 4), 'report': report}[sys.argv[1]]()
