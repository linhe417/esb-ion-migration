"""Round 47: why does BVSE fail within families? ESB with all other Li removed (BVSE-like framework-only view).
Pre-registered: experiments/bvwithin47/protocol.md.
  experiments/dd_venv/bin/python -I -W ignore src/bvwithin47.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/bvwithin47.py report
"""
import json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.core import Composition
import dd_fast, dope37 as D7
from c2_fast import c2_path, percolation_threshold
from s4_struct_run import ANIONS, Q_ION, MAXHOP

ROOT = D7.ROOT; OUT = ROOT/'experiments/bvwithin47'; RUNS = OUT/'runs'; T38 = ROOT/'experiments/twoscale38/table.csv'


def c2_variant(s, ion, cut, drop_other_mobile):
    """s4_struct_run.c2_structure; drop_other_mobile=True also removes every other mobile ion from the atom cloud."""
    ox = dd_fast._oxidation_dict_fast(s.composition)
    el = np.array([site.specie.symbol for site in s]); q = np.array([ox.get(e, 0.0) for e in el])
    cat = np.array([e not in ANIONS for e in el]); M = s.lattice.matrix; F = s.frac_coords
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
    elc, qc, catc = np.tile(el, len(shifts)), np.tile(q, len(shifts)), np.tile(cat, len(shifts))
    groups, vals = {}, {}
    for (i, j, img), d in pairs.items():
        x0 = F[i] @ M; x1 = (F[j] + np.array(img)) @ M; mid = 0.5*(x0 + x1)
        dm = np.sort(np.linalg.norm(cloud - mid, axis=1))
        fp = (tuple(sorted((orb[i], orb[j]))), round(d, 3), tuple(np.round(dm[2:8], 2)))
        if fp in groups: vals[(i, j, img)] = vals[groups[fp]]; continue
        drop = ((atom_of == i) & np.all(shift_of == 0, axis=1)) | ((atom_of == j) & np.all(shift_of == np.array(img), axis=1))
        if drop_other_mobile: drop = drop | (elc == ion)
        c2, ec, L = c2_path(cloud[~drop], elc[~drop], qc[~drop], catc[~drop], x0, x1, Q_ION[ion], cut, return_ec=True)
        vals[(i, j, img)] = (c2, ec, L); groups[fp] = (i, j, img)
    edges = [(idx[i], idx[j], img) for (i, j, img) in vals]; V = np.array([vals[k] for k in vals]) if vals else np.zeros((0, 3))
    return percolation_threshold(len(mob), edges, V[:, 0]) if len(V) else np.nan


def one(a):
    mid, name, check = a; f = RUNS/f'{mid}.json'
    if f.exists(): return
    t0 = time.time(); rec = {'mid': mid}
    try:
        s = D7.load(name); rec['ESB_noLi'] = c2_variant(s, 'Li', D7.CUT, True)
        if check: rec['ESB_full_recomputed'] = c2_variant(s, 'Li', D7.CUT, False)
        rec['status'] = 'ok'
    except Exception as ex: rec['status'] = 'error: ' + repr(ex)
    rec['seconds'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    RUNS.mkdir(parents=True, exist_ok=True); T = pd.read_csv(T38); rng = np.random.default_rng(65471); chk = set(rng.choice(T.mid, 10, replace=False))
    J = [(r.mid, str(r.name), r.mid in chk) for r in T.itertuples()]
    with Pool(w, maxtasksperchild=10) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 20 == 0: print(k, '/', len(J), time.strftime('%H:%M:%S'), flush=True)


def report():
    import twoscale38 as TS
    T = pd.read_csv(T38); R = pd.DataFrame([json.loads(p.read_text()) for p in RUNS.glob('*.json')]).rename(columns={'status': 'status47', 'seconds': 'seconds47'}); D = T.merge(R, on='mid', how='left')
    out = {'n': len(D), 'errors': int((~D.status47.eq('ok')).sum())}
    c = D.dropna(subset=['ESB_full_recomputed']); out['check max |recomputed - C2_0| (finite)'] = float(np.nanmax(np.abs(TS.fin(c.ESB_full_recomputed) - TS.fin(c.C2_0))[np.isfinite(TS.fin(c.C2_0))]))
    out['check finiteness mismatches'] = int((np.isfinite(TS.fin(c.ESB_full_recomputed)) != np.isfinite(TS.fin(c.C2_0))).sum())
    D['ESB_noLi'] = TS.fin(D.ESB_noLi); D['ESB'] = TS.fin(D.ESB); D['lipa'] = -D.neg_lipa
    g = D.group.to_numpy(); fam = [np.where(g == k)[0] for k in np.unique(g)]; fam = [i for i in fam if len(i) >= 2]
    def pairs_conc(col, target, mask_fn=None):
        rows = []
        for f_i, idx in enumerate(fam):
            i, j = np.triu_indices(len(idx), 1); a, b = idx[i], idx[j]
            if mask_fn is not None: m = mask_fn(a, b); a, b = a[m], b[m]
            if not len(a): continue
            x = D[col].to_numpy(float); y = D[target].to_numpy(float); K, v = TS.conc(x[a], x[b], y[a], y[b])
            if v.any(): rows.append((f_i, K[v].mean(), int(v.sum())))
        return rows
    def C(rows, w=None):
        if not rows: return np.nan
        w = np.ones(len(fam)) if w is None else w; num = sum(w[f]*k for f, k, _ in rows); den = sum(w[f] for f, _, _ in rows); return num/den if den > 0 else np.nan
    rng = np.random.default_rng(65470); W = [np.bincount(rng.integers(0, len(fam), len(fam)), minlength=len(fam)).astype(float) for _ in range(2000)]
    ci = lambda f: [float(np.nanpercentile([f(w) for w in W], 2.5)), float(np.nanpercentile([f(w) for w in W], 97.5))]
    rs = {c: pairs_conc(c, 'logsig') for c in ('ESB', 'ESB_noLi', 'BVSE', 'neg_vol', 'neg_lipa')}
    out['C0 within-family (logsig)'] = {c: {'C0': C(r), '95%': ci(lambda w, r=r: C(r, w)), 'n families': len(r)} for c, r in rs.items()}
    out['H1 drop C0(ESB) - C0(ESB_noLi)'] = {'est': C(rs['ESB']) - C(rs['ESB_noLi']), '95%': ci(lambda w: C(rs['ESB'], w) - C(rs['ESB_noLi'], w))}
    out['H1 |C0(noLi) - C0(BVSE)|'] = abs(C(rs['ESB_noLi']) - C(rs['BVSE']))
    h = out['H1 drop C0(ESB) - C0(ESB_noLi)']; out['H1 SUPPORTED'] = bool(h['est'] >= 0.10 and h['95%'][0] > 0 and out['H1 |C0(noLi) - C0(BVSE)|'] <= 0.10)
    D['vol'] = D.vol_per_anion
    rv = {c: pairs_conc(c, 'vol') for c in ('BVSE', 'ESB', 'ESB_noLi')}          # lower descriptor <-> larger volume
    out['C_vol within-family (lower descriptor <-> larger volume)'] = {c: {'C': C(r), '95%': ci(lambda w, r=r: C(r, w))} for c, r in rv.items()}
    b = out['C_vol within-family (lower descriptor <-> larger volume)']['BVSE']; out['H2 SUPPORTED'] = bool(b['C'] < 0.40 and b['95%'][1] < 0.5)
    li = D.lipa.to_numpy()
    for nm, fn in (('pairs with different Li content', lambda a, b: np.abs(li[a] - li[b]) > 1e-6), ('pairs with same Li content', lambda a, b: np.abs(li[a] - li[b]) <= 1e-6)):
        out[f'secondary C0 on {nm}'] = {c: (C(pairs_conc(c, 'logsig', fn)), sum(n for _, _, n in pairs_conc(c, 'logsig', fn))) for c in ('ESB', 'ESB_noLi', 'BVSE', 'neg_vol')}
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); D.to_csv(OUT/'table.csv', index=False); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'run': lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 2), 'report': report}[sys.argv[1]]()
