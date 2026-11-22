"""Round 33 stage 1b (pre-registered: experiments/discover33/protocol.md): carrier gap CG = cheapest unrelaxed Li Frenkel pair
in the ESB energy (+ N3 coordination deficit, nu = 0.3 frozen in round 26).
  experiments/dd_venv/bin/python -I -W ignore src/carrier33.py compute [workers]
  experiments/dd_venv/bin/python -I -W ignore src/carrier33.py evaluate
"""
import json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.ndimage import minimum_filter
from scipy.special import erfc
from pymatgen.core import Structure, Composition
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import dd_fast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/discover33/carrier'; CIF = ROOT/'experiments/screen21/cif'
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
RHO, LAM, NU, B_BV, LOCAL, SPACING = 1.5, 0.1, 0.3, 0.37, 6.5, 0.25
EMPTY_LI, EMPTY_ANY, SEED = 1.0, 0.9, 63300


def carrier_gap(s):
    ox = dd_fast._oxidation_dict_fast(s.composition)
    el = np.array([x.specie.symbol for x in s]); q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANIONS for e in el])
    M = s.lattice.matrix; F = s.frac_coords; li = np.where(el == 'Li')[0]
    try: orb = np.array(SpacegroupAnalyzer(s, symprec=0.01).get_symmetry_dataset().equivalent_atoms)
    except Exception: orb = np.arange(len(s))
    reps = sorted({int(orb[i]) for i in li})
    sp = [abs(np.linalg.det(M))/np.linalg.norm(np.cross(M[(a+1) % 3], M[(a+2) % 3])) for a in range(3)]
    n = [int(math.ceil(LOCAL/x)) + 1 for x in sp]
    shifts = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    cloud = ((F[None] + shifts[:, None]).reshape(-1, 3)) @ M
    atom_of = np.tile(np.arange(len(s)), len(shifts)); zero = np.all(np.repeat(shifts, len(s), axis=0) == 0, axis=1)
    elc, qc, catc = el[atom_of], q[atom_of], cat[atom_of]
    ng = [max(4, int(math.ceil(np.linalg.norm(M[a])/SPACING))) for a in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(k)/k for k in ng], indexing='ij'), -1).reshape(-1, 3); G = g @ M
    # empty-site mask: far from every Li site and from every other atom (minimum image via the cloud)
    def min_dist(P, mask):
        out = np.full(len(P), np.inf)
        for a in range(0, len(P), 4000): out[a:a+4000] = np.linalg.norm(P[a:a+4000, None] - cloud[mask][None], axis=-1).min(1)
        return out
    far_li = min_dist(G, elc == 'Li') > EMPTY_LI; far_any = min_dist(G, elc != 'Li') > EMPTY_ANY
    res = {'n_Li': len(li), 'n_orbits': len(reps), 'grid': ng}; deltas = []
    for i in reps:
        keep = ~((atom_of == i) & zero); c, e_, qq, ca = cloud[keep], elc[keep], qc[keep], catc[keep]
        ri = F[i] @ M; di = np.linalg.norm(c - ri, axis=1)
        rref = np.full(len(c), np.nan)
        for e in set(e_):
            co = CUT.get(e)
            if co is None or not np.isfinite(co): continue
            m = e_ == e; v = di[m][di[m] <= co]
            if len(v): rref[m] = v.mean()
        ok = np.isfinite(rref); an = ok & np.array([x in ANIONS for x in e_])
        def energy(P):
            E = np.empty(len(P)); N = np.empty(len(P))
            for a in range(0, len(P), 2000):
                D = np.maximum(np.linalg.norm(P[a:a+2000, None] - c[None], axis=-1), 1e-3)
                ec = (qq[ca][None]*erfc(D[:, ca]/RHO)/D[:, ca]).sum(1)
                es = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
                E[a:a+2000] = ec + LAM*es; N[a:a+2000] = np.exp((rref[an][None] - D[:, an])/B_BV).sum(1)
            return E, N
        E0, N0 = energy(ri[None]); EG, NG = energy(G)
        Et = lambda E, N: E + NU*np.clip(1 - N/N0[0], 0, None)**2
        e0 = Et(E0, N0)[0]; eg = Et(EG, NG).reshape(ng)
        mins = (minimum_filter(eg, size=3, mode='wrap') == eg).reshape(-1) & far_li & far_any
        deltas.append(float(eg.reshape(-1)[mins].min() - e0) if mins.any() else np.nan)
    res['CG'] = float(np.nanmin(deltas)) if np.isfinite(deltas).any() else np.nan; res['deltas'] = deltas
    try: res['spg'] = int(SpacegroupAnalyzer(s, symprec=0.01).get_space_group_number())
    except Exception: res['spg'] = None
    return res


def job(mid):
    out = OUT/f'{mid}.json'
    if out.exists(): return
    t = time.time(); rec = {'material_id': mid}
    try: rec.update(carrier_gap(Structure.from_file(str(CIF/f'{mid}.cif'))))
    except Exception as ex: rec['error'] = repr(ex)
    rec['seconds'] = time.time() - t; tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


def red(f):
    try: return Composition(f).reduced_formula
    except Exception: return None


def exp_rt():
    m = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', low_memory=False)
    rt = m[m.measurement_temperature_K.between(288, 313) | m.reported_rt.astype(str).str.lower().isin(['true', '1', 'yes'])].copy()
    rt = rt[rt.log10_sigma_S_cm.notna()]; rt['red'] = rt.formula_normalized.map(red)
    return rt.groupby('red').agg(logsig=('log10_sigma_S_cm', 'median'), n_rec=('log10_sigma_S_cm', 'size'),
                                 spg_exp=('space_group_number', lambda x: sorted(set(int(v) for v in x.dropna())) or None))


def targets():
    pool = pd.read_csv(ROOT/'experiments/screen21/pool.csv'); pool['red'] = pool.formula.map(red)
    ex = exp_rt(); val = pool[pool.red.isin(ex.index)].material_id.tolist()
    md = ['mp-985592', 'mp-1211324', 'mp-7535', 'mp-4556', 'mp-985585', 'mp-14495', 'mp-570935', 'mp-1029592', 'mp-9059', 'mp-23582', 'mp-1176851',
          'mp-753546', 'mp-756811', 'mp-753520', 'mp-4586', 'mp-20782', 'mp-28122', 'mp-768197', 'mp-768747', 'mp-1198930']
    sl = pd.read_csv(ROOT/'experiments/discover33/shortlist_all.csv').material_id.tolist()
    return list(dict.fromkeys(md + val + sl)), val


def compute(workers):
    OUT.mkdir(parents=True, exist_ok=True); tg, val = targets()
    print(f'targets {len(tg)} (validation structures {len(val)})', flush=True)
    with Pool(workers) as p:
        for k, _ in enumerate(p.imap_unordered(job, tg), 1):
            if k % 20 == 0: print(k, time.strftime('%H:%M:%S'), flush=True)


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def boot(fn, n, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def evaluate():
    C = pd.DataFrame([json.loads(p.read_text()) for p in OUT.glob('mp-*.json')])
    E = pd.DataFrame([json.loads(p.read_text()) for p in (ROOT/'experiments/screen21/esb').glob('*.json')])[['material_id', 'C2_3D']]
    pool = pd.read_csv(ROOT/'experiments/screen21/pool.csv'); pool['red'] = pool.formula.map(red)
    d = pool.merge(C[['material_id', 'CG', 'spg']], on='material_id', how='left').merge(E, on='material_id', how='left')
    ex = exp_rt(); rows = []
    for f, x in d[d.red.isin(ex.index) & d.CG.notna()].groupby('red'):
        se = ex.loc[f, 'spg_exp']; y = x[x.spg.isin(se)] if se else x.iloc[:0]
        use = y if len(y) else x
        rows.append({'red': f, 'logsig': ex.loc[f, 'logsig'], 'n_rec': int(ex.loc[f, 'n_rec']), 'n_poly': len(x), 'spg_matched': bool(len(y)),
                     'CG': use.CG.median(), 'ESB_3D': use.C2_3D.median(), 'mids': ','.join(use.material_id)})
    V = pd.DataFrame(rows); V.to_csv(OUT.parent/'carrier_validation.csv', index=False); n = len(V)
    y, cg = V.logsig.to_numpy(), V.CG.to_numpy()
    ra = spearman(cg, y); lo_a, hi_a = boot(lambda i: spearman(cg[i], y[i]), n)
    W = V[V.ESB_3D.notna()].reset_index(drop=True); yw = W.logsig.to_numpy()
    z = lambda v: (v - v.mean())/v.std()
    comb = -(z(W.ESB_3D.to_numpy()) + z(W.CG.to_numpy())); esb = -W.ESB_3D.to_numpy()
    rb = spearman(comb, yw) - spearman(esb, yw)
    def db(i):
        Wi = W.iloc[i]; ci = -(z(Wi.ESB_3D.to_numpy()) + z(Wi.CG.to_numpy()))
        return spearman(ci, Wi.logsig.to_numpy()) - spearman(-Wi.ESB_3D.to_numpy(), Wi.logsig.to_numpy())
    lo_b, hi_b = boot(db, len(W))
    out = {'n_validation_formulas': n, 'n_with_ESB': len(W), 'spg_matched': int(V.spg_matched.sum()),
           '(a) rho(CG, logsig)': ra, '(a) 95%': [lo_a, hi_a], '(a) passed': bool(hi_a < 0),
           'rho(-ESB_3D, logsig)': spearman(esb, yw), 'rho(-CG, logsig) on ESB subset': spearman(-W.CG.to_numpy(), yw),
           'rho(combined, logsig)': spearman(comb, yw), '(b) delta rho': rb, '(b) 95%': [lo_b, hi_b], '(b) passed': bool(lo_b > 0)}
    out['CG useful (a and b)'] = out['(a) passed'] and out['(b) passed']
    (OUT.parent/'carrier_summary.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
    # descriptive: calibration set, MD structures, candidates
    k = pd.read_csv(ROOT/'experiments/discover33/known_in_shortlist.csv')[['material_id', 'red']]
    k = k.merge(V[['red', 'logsig']], on='red', how='left').merge(C[['material_id', 'CG']], on='material_id', how='left')
    print('\ncalibration (known compounds in shortlist):'); print(k.sort_values('CG').round(3).to_string(index=False))
    sl = pd.read_csv(ROOT/'experiments/discover33/shortlist_new.csv')[['material_id', 'red', 'C2_3D', 'BVSE_E3D', 'novelty']].merge(C[['material_id', 'CG']], on='material_id', how='left')
    sl.sort_values('CG').to_csv(OUT.parent/'shortlist_new_with_CG.csv', index=False)
    print('\nnew shortlist with CG:'); print(sl.sort_values('CG').round(3).to_string(index=False))


if __name__ == '__main__':
    {'compute': lambda: compute(int(sys.argv[2]) if len(sys.argv) > 2 else 2), 'evaluate': lambda: evaluate()}[sys.argv[1]]()
