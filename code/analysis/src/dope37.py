"""Round 37: parent-only doping response with ESB v1.0 (pre-registered: experiments/dope37/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/dope37.py jobs
  experiments/dd_venv/bin/python -I -W ignore src/dope37.py run [workers]
  experiments/dd_venv/bin/python -I -W ignore src/dope37.py report
"""
import json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.special import erfc
from scipy.optimize import minimize_scalar
from scipy.ndimage import minimum_filter
from scipy.stats import rankdata
from pymatgen.core import Structure, Composition, Lattice, Element
from pymatgen.analysis.bond_valence import BV_PARAMS
import dd_fast
from s4_struct_run import c2_structure, ANIONS

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/dope37'; RUNS = OUT/'runs'
PI = ROOT/'data/processed/physical_integer_v1/structures'; GRID = ROOT/'experiments/coop36/gridsU'
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
SERIES = [5, 10, 12, 15, 17, 20, 64, 138]; PAIRS = [21, 41, 147]
SEEDS = (65000, 65001, 65002); SEED_PERM = 65010; NPERM = 10000
MAXAT, RELTOL = 450, 0.2; CAP, MERGE, EXCL = 2.0, 0.5, 1.5; D_LILI, D_LIX = 1.8, 1.5; B_BV, R_BV = 0.37, 3.5


# ---------------------------------------------------------------- data
def ckey(c):
    f = Composition(c).fractional_composition; return tuple(sorted((e.symbol, round(v, 3)) for e, v in f.items()))


def table():
    D = pd.read_csv(ROOT/'experiments/coop36/doping_premise.csv'); D = D[D.group.isin(SERIES + PAIRS)].copy()
    D['key'] = D.composition.map(ckey); D['num'] = D.mid.str.split('-').str[1].astype(int); return D


def comps(D):
    """per group: list of distinct compositions (sorted by key) with mean label, record count, representative mid."""
    out = {}
    for g, d in D.groupby('group'):
        rows = []
        for k, e in d.groupby('key'):
            rep = e.sort_values('num').iloc[0]
            rows.append({'key': list(map(list, k)), 'composition': rep.composition, 'y': float(e.logsig.mean()), 'n_rec': len(e), 'rep': rep.mid, 'rep_name': str(rep['name']), 'ESB_real': rep.ESB_3D})
        out[int(g)] = sorted(rows, key=lambda r: r['key'])
    return out


def parents(g, C):
    if g == 20: return [i for i, _ in sorted(enumerate(C), key=lambda t: (-t[1]['n_rec'], t[0]))[:3]]
    return list(range(len(C)))


# ---------------------------------------------------------------- physics helpers
def _images(lat, rcut):
    inv = np.linalg.inv(lat).T; n = [int(math.ceil(rcut*np.linalg.norm(inv[i]))) + 1 for i in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing='ij'), -1).reshape(-1, 3); return g @ lat


def ewald(lat, cart, acc=1e-8):
    """point-charge Ewald matrix (1/A), as src/qeq34.ewald_matrix; diagonal set to 0 (potential from the other sites)."""
    n = len(cart); V = abs(np.linalg.det(lat)); eta = math.sqrt(math.pi)*(n/V**2)**(1/6)
    rc = math.sqrt(-math.log(acc))/eta; gc = 2*eta*math.sqrt(-math.log(acc)); d = cart[:, None, :] - cart[None, :, :]; phi = np.zeros((n, n))
    for T in _images(lat, rc):
        r = np.linalg.norm(d + T, axis=-1)
        with np.errstate(divide='ignore', invalid='ignore'): phi += np.where((r > 1e-10) & (r <= rc), erfc(eta*r)/r, 0.0)
    rec = 2*math.pi*np.linalg.inv(lat).T; G = _images(rec, gc); g2 = (G**2).sum(1); m = (g2 > 1e-12) & (g2 <= gc**2); G, g2 = G[m], g2[m]
    w = 4*math.pi/V*np.exp(-g2/(4*eta**2))/g2; ph = cart @ G.T; C, S = np.cos(ph), np.sin(ph); phi += (C*w) @ C.T + (S*w) @ S.T
    np.fill_diagonal(phi, 0.0); return phi


def r0(c, a):
    p, q = BV_PARAMS[Element(c)], BV_PARAMS[Element(a)]; r1, c1, r2, c2 = p['r'], p['c'], q['r'], q['c']
    return r1 + r2 - r1*r2*(math.sqrt(c1) - math.sqrt(c2))**2/(c1*r1 + c2*r2)


def bv_scale(s, ox):
    """isotropic scale s in [0.85, 1.20] minimising the global instability index (Brese-O'Keeffe 1991, b = 0.37)."""
    el = [x.specie.symbol for x in s]; an = np.array([e in ANIONS for e in el])
    ci, pj, _, dist = s.get_neighbor_list(R_BV); m = (~an[ci]) & an[pj]; ci, pj, dist = ci[m], pj[m], dist[m]
    R = np.array([r0(el[i], el[j]) for i, j in zip(ci, pj)]); V = np.array([abs(ox.get(e, 0.0)) for e in el])
    has = np.zeros(len(el), bool); has[ci] = True; has[pj] = True; has &= V > 0
    def gii(k):
        b = np.exp((R - k*dist)/B_BV); S = np.bincount(ci, b, len(el)) + np.bincount(pj, b, len(el))
        return float(np.sqrt(np.mean((S[has] - V[has])**2)))
    r = minimize_scalar(gii, bounds=(0.85, 1.20), method='bounded', options={'xatol': 1e-5}); return float(r.x), float(r.fun)


def grid_minima(mid, s0):
    z = np.load(GRID/f'{mid}.npz'); data = z['data']; cell = z['cell']; li = z['li_frac'] % 1.0
    assert np.allclose(cell, s0.lattice.matrix, atol=1e-3), 'grid cell mismatch'
    g = data[:-1, :-1, :-1]; n = np.array(g.shape)
    idx = np.argwhere((g == minimum_filter(g, size=3, mode='wrap')) & (g <= g.min() + CAP)); e = g[tuple(idx.T)]; fr = idx/n
    lat = Lattice(cell); keep = []
    for k in np.argsort(e):
        if not keep or lat.get_all_distances(fr[k][None], fr[keep]).min() > MERGE: keep.append(k)
    fr = fr[keep]
    if len(fr) and len(li): fr = fr[lat.get_all_distances(fr, li).min(1) > EXCL]
    return fr


# ---------------------------------------------------------------- virtual doping
def plan(s0, target):
    """smallest diagonal repeat representing the composition change; returns (rep, target counts) or (None, reason)."""
    N = {e.symbol: int(round(v)) for e, v in s0.composition.items()}; tc = Composition(target)
    Ap = sum(v for e, v in N.items() if e in ANIONS); At = sum(v for e, v in tc.items() if e.symbol in ANIONS)
    t = {e.symbol: v*Ap/At for e, v in tc.items()}; els = sorted(set(N) | set(t)); dl = {e: t.get(e, 0.0) - N.get(e, 0) for e in els}
    w = [s0.volume/np.linalg.norm(np.cross(s0.lattice.matrix[(k + 1) % 3], s0.lattice.matrix[(k + 2) % 3])) for k in range(3)]
    reps = sorted([(a, b, c) for a in range(1, 5) for b in range(1, 5) for c in range(1, 5)], key=lambda r: (r[0]*r[1]*r[2], -min(r[k]*w[k] for k in range(3))))
    for r in reps:
        k = r[0]*r[1]*r[2]
        if len(s0)*k > MAXAT: continue
        ok = True; T = {}
        for e in els:
            x = dl[e]*k; n = int(round(x))
            if abs(x) > 1e-6 and (n == 0 or abs(n - x) > RELTOL*abs(x)): ok = False; break
            T[e] = N.get(e, 0)*k + (n if abs(x) > 1e-6 else 0)
            if T[e] < 0: ok = False; break
        if ok: return r, {e: v for e, v in T.items() if v > 0}
    return None, 'not representable within %d atoms' % MAXAT


def load(name):
    from ase.io import read
    from pymatgen.io.ase import AseAtomsAdaptor
    return AseAtomsAdaptor.get_structure(read(str(PI/f'{name}_s42.extxyz')))


def build(pmid, pname, target, seed):
    s0 = load(pname); rep, T = plan(s0, target)
    if rep is None: return None, {'status': T}
    s = s0.copy(); s.make_supercell(rep); lat = s.lattice
    ox_t = dd_fast._oxidation_dict_fast(Composition(T)); ox_p = dd_fast._oxidation_dict_fast(s0.composition); qm = {**ox_p, **ox_t}
    cand = grid_minima(pmid, s0); sh = np.array([(a, b, c) for a in range(rep[0]) for b in range(rep[1]) for c in range(rep[2])], float)
    cand = ((cand[None] + sh[:, None]).reshape(-1, 3)/np.array(rep)) if len(cand) else np.zeros((0, 3))
    nA = len(s); fr = np.vstack([s.frac_coords % 1.0, cand % 1.0]); sp = [x.specie.symbol for x in s] + [None]*len(cand)
    Phi = ewald(lat.matrix, fr @ lat.matrix); q = np.array([qm[e] if e else 0.0 for e in sp]); phi = Phi @ q
    rng = np.random.default_rng(seed); noise = 1e-6*rng.random(len(sp)); info = {'rep': list(rep), 'n_cand_grid': int(len(cand))}
    def setq(i, e):
        nonlocal phi
        qn = qm[e] if e else 0.0; phi = phi + (qn - q[i])*Phi[:, i]; q[i] = qn; sp[i] = e
    cnt = lambda e: sum(1 for x in sp if x == e)
    vac = []
    for cls in ('cation', 'anion'):
        isc = (lambda e: e not in ANIONS and e != 'Li') if cls == 'cation' else (lambda e: e in ANIONS)
        els = sorted({e for e in T if isc(e)} | {e for e in sp if e and isc(e)})
        Dq = {e: T.get(e, 0) - cnt(e) for e in els}; add = {e: v for e, v in Dq.items() if v > 0}; rem = {e: -v for e, v in Dq.items() if v < 0}
        if cls == 'anion' and sum(add.values()) != sum(rem.values()): return None, {'status': 'anion imbalance'}
        for _ in range(min(sum(add.values()), sum(rem.values()))):
            sites = np.array([i for i, e in enumerate(sp) if e in rem and rem[e] > 0]); best = None
            for d in [e for e in add if add[e] > 0]:
                sc = (qm[d] - q[sites])*phi[sites] + noise[sites]; k = int(np.argmin(sc))
                if best is None or sc[k] < best[0]: best = (sc[k], d, int(sites[k]))
            _, d, i = best; rem[sp[i]] -= 1; add[d] -= 1; setq(i, d)
        for _ in range(sum(rem.values())):                                # excess host -> vacancy (Li candidate)
            sites = np.array([i for i, e in enumerate(sp) if e in rem and rem[e] > 0]); k = int(sites[np.argmax(q[sites]*phi[sites] - noise[sites])])
            rem[sp[k]] -= 1; setq(k, None); vac.append(k)
        for _ in range(sum(add.values())):                                # excess dopant -> Li site
            sites = np.array([i for i, e in enumerate(sp) if e == 'Li']); best = None
            for d in [e for e in add if add[e] > 0]:
                sc = (qm[d] - 1.0)*phi[sites] + noise[sites]; k = int(np.argmin(sc))
                if best is None or sc[k] < best[0]: best = (sc[k], d, int(sites[k]))
            _, d, i = best; add[d] -= 1; setq(i, d)
    need = T.get('Li', 0) - cnt('Li'); info['li_change'] = int(need); info['n_vacated'] = len(vac)
    for _ in range(max(0, -need)):
        sites = np.array([i for i, e in enumerate(sp) if e == 'Li']); setq(int(sites[np.argmax(phi[sites] - noise[sites])]), None)
    if need > 0:
        D = lat.get_all_distances(fr, fr); pool = set(vac) | set(range(nA, len(sp)))
        for _ in range(need):
            occ = np.array([i for i, e in enumerate(sp) if e]); li = np.array([i for i in occ if sp[i] == 'Li']); fw = np.array([i for i in occ if sp[i] != 'Li'])
            ok = [c for c in pool if sp[c] is None and (not len(li) or D[c, li].min() >= D_LILI) and (not len(fw) or D[c, fw].min() >= D_LIX)]
            if not ok: return None, {'status': 'not enough Li candidate sites', **info}
            ok = np.array(ok); c = int(ok[np.argmin(phi[ok] + noise[ok])]); setq(c, 'Li'); pool.discard(c)
    occ = [i for i, e in enumerate(sp) if e]; v = Structure(lat, [sp[i] for i in occ], fr[occ])
    got = {e.symbol: int(round(x)) for e, x in v.composition.items()}
    if got != T: return None, {'status': f'composition mismatch {got} vs {T}', **info}
    ox_v = dd_fast._oxidation_dict_fast(v.composition); sv, gv = bv_scale(v, ox_v); s0p = s0.copy(); s0p.make_supercell(rep); sp_, gp = bv_scale(s0p, ox_p)
    v = Structure(Lattice(lat.matrix*sv/sp_), v.species, v.frac_coords)
    info.update({'status': 'ok', 'scale': sv/sp_, 'gii_v': gv, 'gii_p': gp, 'n_atoms': len(v)}); return v, info


# ---------------------------------------------------------------- jobs
def jobs():
    D = table(); C = comps(D); J = []
    for g in SERIES + PAIRS:
        for p in parents(g, C[g]):
            for t in range(len(C[g])):
                if t == p: J.append({'g': g, 'p': p, 't': t, 'seed': None})
                else: J.extend({'g': g, 'p': p, 't': t, 'seed': sd} for sd in SEEDS)
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'comps.json').write_text(json.dumps({str(k): v for k, v in C.items()}, indent=1))
    (OUT/'jobs.json').write_text(json.dumps(J)); print(len(J), 'jobs;', {g: [C[g][p]['composition'] for p in parents(g, C[g])] for g in SERIES + PAIRS if g in (20,)})
    print('parents per group:', {g: len(parents(g, C[g])) for g in SERIES + PAIRS}, 'distinct comps:', {g: len(C[g]) for g in SERIES + PAIRS})


def one(j):
    f = RUNS/f"{j['g']}_{j['p']}_{j['t']}_{j['seed']}.json"
    if f.exists(): return
    C = json.loads((OUT/'comps.json').read_text())[str(j['g'])]; P, Tg = C[j['p']], C[j['t']]; t0 = time.time(); rec = dict(j)
    try:
        if j['seed'] is None: v = load(P['rep_name']); rec['status'] = 'ok (parent itself)'
        else: v, info = build(P['rep'], P['rep_name'], Tg['composition'], j['seed']); rec.update(info)
        if v is not None:
            r = c2_structure(v, 'Li', CUT); rec['ESB'] = r['C2_3D']
            rec['vol_per_anion'] = v.volume/sum(1 for x in v if x.specie.symbol in ANIONS)
    except Exception as ex: rec['status'] = 'error: ' + repr(ex)
    rec['seconds'] = time.time() - t0; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(f)


def run(w):
    RUNS.mkdir(parents=True, exist_ok=True); J = json.loads((OUT/'jobs.json').read_text())
    J = sorted(J, key=lambda j: (j['seed'] is not None, j['g'] == 20, j['g'], j['p'], j['t'], str(j['seed'])))
    with Pool(w, maxtasksperchild=10) as p:
        for k, _ in enumerate(p.imap_unordered(one, J), 1):
            if k % 25 == 0: print(k, '/', len(J), time.strftime('%H:%M:%S'), flush=True)


# ---------------------------------------------------------------- report
def srho(a, b):
    a, b = rankdata(a), rankdata(b)
    if a.std() == 0 or b.std() == 0: return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def report():
    C = {int(k): v for k, v in json.loads((OUT/'comps.json').read_text()).items()}
    R = pd.DataFrame([json.loads(p.read_text()) for p in RUNS.glob('*.json')]); R['seed'] = R.seed.astype(object)
    ok = R.status.str.startswith('ok') & R.ESB.notna() if 'ESB' in R else R.status.str.startswith('ok')
    R['E'] = np.where(R.status.str.startswith('ok'), R.get('ESB', np.nan).fillna(np.inf), np.nan)
    A = R.groupby(['g', 'p', 't']).agg(E=('E', lambda v: np.nan if v.isna().any() else float(np.median(v))),
                                       vol=('vol_per_anion', 'median'), n=('E', 'size'), status=('status', lambda v: '; '.join(sorted(set(v))))).reset_index()
    A['y'] = [C[g][t]['y'] for g, t in zip(A.g, A.t)]; A['comp'] = [C[g][t]['composition'] for g, t in zip(A.g, A.t)]
    A['lipa'] = [(lambda c: c['Li']/sum(v for e, v in c.items() if e.symbol in ANIONS))(Composition(C[g][t]['composition'])) for g, t in zip(A.g, A.t)]
    A.to_csv(OUT/'virtual_table.csv', index=False)
    bad = A[A.E.isna()]; print('dropped (parent, target):', len(bad)); print(bad[['g', 'p', 't', 'comp', 'status']].to_string(index=False) if len(bad) else '')
    use = A[A.E.notna()]
    def M(col, sign, yperm=None):
        per = {}
        for g in SERIES:
            rs = []
            for p, d in use[use.g == g].groupby('p'):
                y = d.y.to_numpy() if yperm is None else np.array([yperm[g][t] for t in d.t])
                rs.append(srho(sign*d[col].to_numpy(), y) if len(d) >= 3 else 0.0)
            per[g] = float(np.mean(rs)) if rs else 0.0
        return float(np.mean(list(per.values()))), per
    out = {}
    for name, col, sign in [('ESB', 'E', -1), ('vol_per_anion', 'vol', +1), ('Li_per_anion', 'lipa', +1)]:
        m, per = M(col, sign); out[name] = {'M': m, 'per series': per, 'n series >0': int(sum(v > 0 for v in per.values()))}
    rng = np.random.default_rng(SEED_PERM); null = []
    for _ in range(NPERM):
        yp = {g: dict(zip(range(len(C[g])), rng.permutation([c['y'] for c in C[g]]))) for g in SERIES}; null.append(M('E', -1, yp)[0])
    out['ESB']['perm p'] = float(np.mean(np.array(null) >= out['ESB']['M']))
    c = {'1 M>=0.30': out['ESB']['M'] >= 0.30, '2 >=6/8 series >0': out['ESB']['n series >0'] >= 6, '3 perm p<0.05': out['ESB']['perm p'] < 0.05,
         '4 M(ESB)-M(vol)>=0.10': out['ESB']['M'] - out['vol_per_anion']['M'] >= 0.10}
    out['criteria'] = c; out['USEFUL'] = bool(all(c.values()))
    acc = {}                                                                # secondary: directional accuracy of ordered (parent, target) pairs
    for g in SERIES + PAIRS:
        d = use[use.g == g]; v = []
        for p, e in d.groupby('p'):
            base = e[e.t == p]
            if not len(base): continue
            for r in e[e.t != p].itertuples():
                dE, dy = r.E - base.E.iloc[0], r.y - base.y.iloc[0]
                if dy != 0: v.append(0.5 if dE == 0 or not np.isfinite(dE) and not np.isfinite(r.E) and not np.isfinite(base.E.iloc[0]) else float(np.sign(-dE) == np.sign(dy)))
        acc[g] = (float(np.mean(v)), len(v)) if v else (None, 0)
    out['secondary: direction accuracy per group (acc, n)'] = acc
    out['secondary: series mean direction accuracy'] = float(np.mean([acc[g][0] for g in SERIES if acc[g][0] is not None]))
    out['secondary: pairs correct'] = [acc[g] for g in PAIRS]
    out['n jobs'] = len(R); out['n ok'] = int(R.status.str.startswith('ok').sum())
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
    print(use.sort_values(['g', 'p', 'y'])[['g', 'p', 't', 'comp', 'y', 'E', 'vol', 'status']].round(3).to_string(index=False))


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'jobs': jobs()
    elif m == 'run': run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif m == 'report': report()
    elif m == 'one':
        j = {'g': int(sys.argv[2]), 'p': int(sys.argv[3]), 't': int(sys.argv[4]), 'seed': None if sys.argv[5] == 'None' else int(sys.argv[5])}; RUNS.mkdir(parents=True, exist_ok=True); one(j)
        print(json.loads((RUNS/f"{j['g']}_{j['p']}_{j['t']}_{j['seed']}.json").read_text()))
