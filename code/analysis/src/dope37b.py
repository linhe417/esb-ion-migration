"""Round 37b (exploratory, pre-registered in experiments/dope37/protocol.md): ESB-Shannon (round-34 absolute anion reference)
on (1) the real structures of the round-36 premise test and (2) the round-37 parent-only virtual structures (regenerated).
  experiments/dd_venv/bin/python -I -W ignore src/dope37b.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/dope37b.py report
"""
import csv, json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.special import erfc
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import dd_fast
import dope37 as D7
from c2_fast import RHO, LAM, NSLICE, RADII, LOCAL, _offsets, percolation_threshold
from s4_struct_run import ANIONS, Q_ION, MAXHOP

ROOT = D7.ROOT; OUT = ROOT/'experiments/dope37'; RUNS = OUT/'runs_b'
_ROM = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10, 'XI': 11, 'XII': 12, 'XIV': 14}
_SH = {}
for _r in csv.DictReader(open(ROOT/'data/external/shannon_radii.csv')):
    _cn = next((v for k, v in sorted(_ROM.items(), key=lambda kv: -len(kv[0])) if _r['CN'].startswith(k)), None)
    if _cn: _SH.setdefault((_r['element'], int(_r['oxidation'])), []).append((_cn, float(_r['ionic_A'])))


def shannon(el, ox):
    v = _SH.get((el, int(round(ox))))
    if not v: return None
    best = min(abs(c - 6) for c, _ in v); return float(np.mean([r for c, r in v if abs(c - 6) == best]))


R_LI = shannon('Li', 1)


def c2_path2(cart, elem, q, cation, x0, x1, q_m, cutoff):
    """c2_fast.c2_path (v1.0) and the Shannon variant from one geometry: returns (v1.0, Shannon, L)."""
    H = x1 - x0; L = float(np.linalg.norm(H)); u = H/L; mid = 0.5*(x0 + x1)
    keep = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + RADII[-1] + LOCAL
    c, el, qq, cat = cart[keep], elem[keep], q[keep], cation[keep]
    d0 = np.linalg.norm(c - x0, axis=1); d1 = np.linalg.norm(c - x1, axis=1); rref = np.full(len(c), np.nan)
    for e in set(el):
        co = cutoff.get(e)
        if co is None or not np.isfinite(co): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= co], d1[m][d1[m] <= co]])
        if len(v): rref[m] = v.mean()
    rsh = rref.copy()
    for e in set(el[~cat]):
        m = (el == e) & ~cat & np.isfinite(rref)
        if m.any():
            ra = shannon(e, qq[m][0])
            if ra is not None: rsh[m] = R_LI + ra
    ok = np.isfinite(rref)
    off = _offsets(u); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
    Dm = np.maximum(np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=-1), 1e-3)
    Ec = q_m*(qq[cat][None, :]*erfc(Dm[:, cat]/RHO)/Dm[:, cat]).sum(1)
    out = []
    for r in (rref, rsh):
        E = Ec + LAM*(np.clip(r[ok][None, :] - Dm[:, ok], 0, None)**2).sum(1); g = E[2:].reshape(NSLICE, len(off))
        out.append(float(g.min(1).max() - (E[0] + E[1])/2))
    return out[0], out[1], L


def c2_structure2(s, ion, cut):
    """s4_struct_run.c2_structure with both variants; returns {'C2_3D', 'SH_3D'}."""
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
        vals[(i, j, img)] = c2_path2(cloud[~drop], elc[~drop], qc[~drop], catc[~drop], x0, x1, Q_ION[ion], cut); groups[fp] = (i, j, img)
    edges = [(idx[i], idx[j], img) for (i, j, img) in vals]; V = np.array([vals[k] for k in vals]) if vals else np.zeros((0, 3))
    return {nm: (percolation_threshold(len(mob), edges, V[:, c]) if len(V) else np.nan) for c, nm in enumerate(['C2_3D', 'SH_3D'])}


def jobs():
    J = [{'kind': 'virtual', **j} for j in json.loads((OUT/'jobs.json').read_text())]
    P = pd.read_csv(ROOT/'experiments/coop36/doping_premise.csv'); S = json.loads((ROOT/'experiments/coop36/doping_sets.json').read_text())
    J += [{'kind': 'real', 'mid': r.mid, 'name': str(r.name)} for r in P.itertuples() if r.group in S['series'] + S['pairs']]
    return J


def fname(j): return RUNS/(f"real_{j['mid']}.json" if j['kind'] == 'real' else f"{j['g']}_{j['p']}_{j['t']}_{j['seed']}.json")


def one(j):
    f = fname(j)
    if f.exists(): return
    t0 = time.time(); rec = dict(j)
    try:
        if j['kind'] == 'real': v = D7.load(j['name']); rec['status'] = 'ok'
        else:
            C = json.loads((OUT/'comps.json').read_text())[str(j['g'])]; P, Tg = C[j['p']], C[j['t']]
            if j['seed'] is None: v = D7.load(P['rep_name']); rec['status'] = 'ok (parent itself)'
            else: v, info = D7.build(P['rep'], P['rep_name'], Tg['composition'], j['seed']); rec.update(info)
        if v is not None: rec.update(c2_structure2(v, 'Li', D7.CUT))
    except Exception as ex: rec['status'] = 'error: ' + repr(ex)
    rec['seconds'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    RUNS.mkdir(parents=True, exist_ok=True); J = jobs(); J = sorted(J, key=lambda j: (j['kind'] != 'real', j.get('g') == 20, str(j.get('seed'))))
    with Pool(w, maxtasksperchild=10) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 25 == 0: print(k, '/', len(J), time.strftime('%H:%M:%S'), flush=True)


def report():
    out = {}
    # --- implementation check: v1.0 values must reproduce round 37
    R7 = {(r['g'], r['p'], r['t'], r['seed']): r for r in (json.loads(p.read_text()) for p in (OUT/'runs').glob('*.json'))}
    Rb = [json.loads(p.read_text()) for p in RUNS.glob('*.json')]; RV = [r for r in Rb if r['kind'] == 'virtual']; diffs = []
    for r in RV:
        a = R7.get((r['g'], r['p'], r['t'], r['seed']))
        if a and 'ESB' in a and 'C2_3D' in r:
            x, y = a['ESB'], r['C2_3D']
            diffs.append(0.0 if (x is None or not np.isfinite(x)) and (y is None or not np.isfinite(y)) else abs((x if x is not None else np.inf) - (y if y is not None else np.inf)))
    out['check: max |v1.0 - round37|'] = float(np.max(diffs)) if diffs else None; out['check: n compared'] = len(diffs)
    # --- (1) real structures, round-36 premise metrics
    P = pd.read_csv(ROOT/'experiments/coop36/doping_premise.csv'); S = json.loads((ROOT/'experiments/coop36/doping_sets.json').read_text())
    RR = pd.DataFrame([r for r in Rb if r['kind'] == 'real'])[['mid', 'C2_3D', 'SH_3D']]; P = P.merge(RR, on='mid', how='left')
    out['check: real v1.0 vs stored ESB_3D max diff'] = float(np.nanmax(np.abs(P.C2_3D - P.ESB_3D)))
    for c in ('C2_3D', 'SH_3D'): P['-' + c] = -P.groupby('group')[c].transform(lambda v: v.fillna(np.nanmax(v) + 1 if v.notna().any() else 0))
    ser = P[P.group.isin(S['series'])]; prs = P[P.group.isin(S['pairs'])]; rng = np.random.default_rng(64970)
    for k in ('-C2_3D', '-SH_3D'):
        per = {int(g): D7.srho(d[k].to_numpy(), d.logsig.to_numpy()) for g, d in ser.groupby('group')}; obs = float(np.mean(list(per.values())))
        groups = [d for _, d in ser.groupby('group')]
        null = [np.mean([D7.srho(rng.permutation(d[k].to_numpy()), d.logsig.to_numpy()) for d in groups]) for _ in range(10000)]
        acc = []
        for g, d in prs.groupby('group'):
            a, b = d.iloc[0], d.iloc[1]; ds, dy = a[k] - b[k], a.logsig - b.logsig; acc.append(0.5 if ds == 0 else float(np.sign(ds) == np.sign(dy)))
        out['real ' + k] = {'mean rho': obs, 'per series': per, 'n series >0': int(sum(v > 0 for v in per.values())), 'perm p': float(np.mean(np.array(null) >= obs)), 'pairs correct': float(np.mean(acc))}
    out['real: Shannon keeps the niche (mean>=0.30 and >=6/8)'] = bool(out['real -SH_3D']['mean rho'] >= 0.30 and out['real -SH_3D']['n series >0'] >= 6)
    P.to_csv(OUT/'real_b.csv', index=False)
    # --- (2) parent-only virtual structures, round-37 criteria with SH_3D
    for r in RV:
        r['ESB'] = r.get('SH_3D'); a = R7.get((r['g'], r['p'], r['t'], r['seed'])) or {}; r['vol_per_anion'] = a.get('vol_per_anion')   # same structures as round 37
    tmp = OUT/'runs_b_view'; (tmp/'runs').mkdir(parents=True, exist_ok=True)
    for f in tmp.glob('**/*.json'): f.unlink()
    for r in RV: (tmp/'runs'/f"{r['g']}_{r['p']}_{r['t']}_{r['seed']}.json").write_text(json.dumps(r, default=float))
    D7.RUNS = tmp/'runs'; D7.OUT = tmp
    import shutil; shutil.copy(OUT/'comps.json', tmp/'comps.json')
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): D7.report()
    v = json.loads((tmp/'results.json').read_text()); out['virtual (SH_3D)'] = v
    (OUT/'results_b.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
    (OUT/'report_b_tables.txt').write_text(buf.getvalue())


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'run': run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif m == 'report': report()
    elif m == 'test':
        j = {'kind': 'virtual', 'g': int(sys.argv[2]), 'p': int(sys.argv[3]), 't': int(sys.argv[4]), 'seed': None if sys.argv[5] == 'None' else int(sys.argv[5])}
        RUNS.mkdir(parents=True, exist_ok=True); one(j); print(json.loads(fname(j).read_text()))
