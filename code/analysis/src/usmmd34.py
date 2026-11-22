"""Round 34: large-scale validation of multi-temperature mini MD on USMNet (pre-registered: experiments/usm_md34/protocol.md).
  experiments/sim_venv/bin/python -W ignore -m src.usmmd34 prep
  MD_THREADS=2 experiments/sim_venv/bin/python -W ignore -m src.usmmd34 worker          (x2)
  experiments/bvse_venv/bin/python -W ignore -m src.usmmd34 bvse
  experiments/sim_venv/bin/python -W ignore -m src.usmmd34 report
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/usm_md34'; STRUCT = ROOT/'data/processed/physical_integer_v1/structures'
MAN = OUT/'manifest.json'; MAIN_T, LOW_T = [700, 850, 1000], [600, 500]
SEED_BOOT, B = 64900, 2000
PEROV = {'180629', '180630', '180631', '180632', '254045', '254046', '254047', '254048'}


def _md():
    from . import md33 as M
    M.CIF = OUT/'cifs'; M.OUT = OUT
    for r in json.loads(MAN.read_text()): M.NAME[r['mid']] = r['name']
    return M


def prep():
    import math
    import ase.io
    import pandas as pd
    from pymatgen.io.ase import AseAtomsAdaptor
    c = pd.read_csv(ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv'); c = c[c.log_target.notna()]
    esb = pd.read_csv(ROOT/'experiments/discover33/usm_validation.csv').set_index('name')
    (OUT/'cifs').mkdir(parents=True, exist_ok=True); rows = []
    for i, r in enumerate(c.itertuples()):
        f = STRUCT/f'{r.name}_s42.extxyz'
        if not f.exists(): continue
        a = ase.io.read(f); s = AseAtomsAdaptor.get_structure(a); mid = f'usm-{i + 1}'
        lat = a.cell.array; V = abs(np.linalg.det(lat)); w = [V/np.linalg.norm(np.cross(lat[(k + 1) % 3], lat[(k + 2) % 3])) for k in range(3)]
        n6 = len(a)*int(np.prod([max(1, math.ceil(6.0/x)) for x in w]))
        s.to(filename=str(OUT/'cifs'/f'{mid}.cif'))
        e = esb.loc[str(r.name)] if str(r.name) in esb.index else None
        rows.append({'mid': mid, 'name': str(r.name), 'composition': r.composition, 'chem': r.chemistry_class, 'logsig': float(r.log_target),
                     'fast': bool(r.log_target >= -4), 'group': int(r.leakage_group_id), 'n6': n6, 'perovskite_family': str(r.name) in PEROV,
                     'ESB_3D': (float(e.C2_3D) if e is not None and np.isfinite(e.C2_3D) else None)})
    MAN.write_text(json.dumps(rows, indent=1)); print(len(rows), 'structures;', sum(r['fast'] for r in rows), 'fast;', sum(r['n6'] for r in rows), 'atoms total')


def need_low(M, mid):
    temps = MAIN_T + [T for T in LOW_T if (OUT/f'mini_{mid}_{T}.json').exists()]
    if not all((OUT/f'mini_{mid}_{T}.json').exists() for T in temps): return None
    f = M.arr_fit(mid, temps)
    if f['n_valid'] >= 2 or not any(v and v['melted_new'] for v in f['per_T'].values()): return None
    return next((T for T in LOW_T if T not in temps), None)


def worker():
    M = _md(); M.setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device='cpu', verbose=False); lock = OUT/'locks'; lock.mkdir(exist_ok=True)
    R = sorted(json.loads(MAN.read_text()), key=lambda r: r['n6']); main = [(r['mid'], T) for r in R for T in MAIN_T]
    while True:
        todo = [(m, T) for m, T in main if not (OUT/f'mini_{m}_{T}.json').exists() and not (OUT/f'mini_{m}_{T}.error').exists()]
        todo += [(r['mid'], T) for r in R if (T := need_low(M, r['mid'])) is not None and not (OUT/f"mini_{r['mid']}_{T}.json").exists()]
        if not todo: return
        took = False
        for mid, T in todo:
            if (OUT/f'mini_{mid}_{T}.error').exists() or not M.take_lock(lock/f'{mid}_{T}.lock'): continue
            took = True; t = time.time()
            try:
                r = M.run_md(mid, T, model, prod_ps=M.MINI_PROD, eq_ps=M.MINI_EQ, prefix='mini_', width=M.MINI_WIDTH)
                print(f'{time.strftime("%m-%d %H:%M")} {mid} {M.NAME[mid]} {T} K: D {r["D_cm2_s"]:.2e} msdLi {r["msd_Li_end_A2"]:.2f} '
                      f'| {r["n_atoms"]} atoms {(time.time() - t)/60:.1f} min', flush=True)
            except Exception as ex:
                (OUT/f'mini_{mid}_{T}.error').write_text(repr(ex)); print(mid, T, 'ERROR', repr(ex), flush=True)
            break
        if not took:
            pending = [(m, T) for m, T in todo if not (OUT/f'mini_{m}_{T}.error').exists()]
            if not pending: return
            time.sleep(30)


def bvse():
    import ase.io
    from bvlain import Lain
    from pymatgen.io.ase import AseAtomsAdaptor
    res = {}
    for r in json.loads(MAN.read_text()):
        t = time.time()
        try:
            s = AseAtomsAdaptor.get_structure(ase.io.read(STRUCT/f"{r['name']}_s42.extxyz"))
            c = Lain(verbose=False); c.read_structure(s); c.bvse_distribution(mobile_ion='Li1+', r_cut=10, resolution=0.2, k=100)
            e = c.percolation_barriers(encut=10.0); res[r['mid']] = {'E_3D': (float(e['E_3D']) if e.get('E_3D') is not None and np.isfinite(e['E_3D']) else None),
                                                                      'seconds': time.time() - t}
        except Exception as ex:
            res[r['mid']] = {'E_3D': None, 'error': repr(ex)}
        print(r['mid'], r['name'], res[r['mid']], flush=True)
    (OUT/'bvse.json').write_text(json.dumps(res, indent=1))


ANION_OK = {'N': -3, 'O': -2, 'S': -2, 'Se': -2, 'Te': -2, 'F': -1, 'Cl': -1, 'Br': -1, 'I': -1}   # bvlain Li+ table


def formal_oxi(s):
    """Composition-based formal oxidation states (protocol amendment 1): ICSD-ranked pymatgen guesses, Li fixed +1,
    first guess with an integer state for every element. Returns ({element: state}, None) or (None, reason)."""
    try: gs = s.composition.oxi_state_guesses(oxi_states_override={'Li': [1]}, max_sites=-1)
    except Exception as ex: return None, f'oxi_state_guesses failed: {ex!r}'
    for g in gs:
        if all(abs(v - round(v)) < 1e-6 for v in g.values()):
            ox = {e: int(round(v)) for e, v in g.items()}; bad = [e for e, v in ox.items() if v < 0 and ANION_OK.get(e) != v]
            return (None, f'no bvlain Li+ parameters for anion(s) {bad} in {ox}') if bad else (ox, None)
    return None, 'no integer charge-balanced assignment'


def bvse_fix():
    """Amendment 1: rerun BVSE with formal oxidation states wherever BVAnalyzer failed or disagrees site by site."""
    import ase.io
    from bvlain import Lain
    from pymatgen.analysis.bond_valence import BVAnalyzer
    from pymatgen.io.ase import AseAtomsAdaptor
    old = json.loads((OUT/'bvse.json').read_text()); f = OUT/'bvse_formal.json'; res = json.loads(f.read_text()) if f.exists() else {}
    for r in json.loads(MAN.read_text()):
        mid = r['mid']
        if mid in res: continue
        s = AseAtomsAdaptor.get_structure(ase.io.read(STRUCT/f"{r['name']}_s42.extxyz")); ox, why = formal_oxi(s); t = time.time()
        if ox is None: res[mid] = {'E_3D': None, 'method': 'not applicable', 'reason': why}
        else:
            per_site = [ox[x.specie.symbol] for x in s]
            try: same = [int(v) for v in BVAnalyzer(forbidden_species=['O-', 'P3-']).get_valences(s)] == per_site
            except Exception: same = False
            if same and old.get(mid, {}).get('E_3D') is not None and 'error' not in old[mid]:
                res[mid] = {**old[mid], 'method': 'BVAnalyzer = formal (unchanged)'}
            else:
                try:
                    s2 = s.copy(); s2.add_oxidation_state_by_element(ox); c = Lain(verbose=False); c.read_structure(s2, oxi_check=False)
                    c.bvse_distribution(mobile_ion='Li1+', r_cut=10, resolution=0.2, k=100); e = c.percolation_barriers(encut=10.0)
                    res[mid] = {'E_3D': (float(e['E_3D']) if e.get('E_3D') is not None and np.isfinite(e['E_3D']) else None),
                                'method': 'formal (recomputed)', 'oxi': ox, 'seconds': time.time() - t}
                except Exception as ex: res[mid] = {'E_3D': None, 'method': 'formal (recomputed)', 'oxi': ox, 'error': repr(ex)}
        print(mid, r['name'], res[mid], flush=True); f.write_text(json.dumps(res, indent=1))


def report():
    import pandas as pd
    M = _md(); R = json.loads(MAN.read_text()); bv = json.loads((OUT/'bvse_formal.json').read_text()); bv0 = json.loads((OUT/'bvse.json').read_text())
    for r in R:
        temps = MAIN_T + [T for T in LOW_T if (OUT/f"mini_{r['mid']}_{T}.json").exists()]
        done = all((OUT/f"mini_{r['mid']}_{T}.json").exists() or (OUT/f"mini_{r['mid']}_{T}.error").exists() for T in MAIN_T)
        r['md_done'] = done; f = M.arr_fit(r['mid'], temps) if done else None
        r['score'] = f['score'] if f else np.nan; r['Ea'] = f.get('Ea_eV') if f else None; r['log_sigma_RT'] = f.get('log_sigma_RT') if f else None
        r['n_valid'] = f['n_valid'] if f else None; r['BVSE'] = bv.get(r['mid'], {}).get('E_3D'); r['BVSE_literal'] = bv0.get(r['mid'], {}).get('E_3D')
        r['md_errors'] = sum((OUT/f"mini_{r['mid']}_{T}.error").exists() for T in MAIN_T + LOW_T)
    D = pd.DataFrame(R); D = D[D.md_done]
    worst = lambda v, hi: v.fillna(hi)                            # non-percolating / failed -> worst
    D['bv'] = -worst(D.BVSE.astype(float), np.nanmax(D.BVSE.astype(float)) + 1)
    D['es'] = -worst(D.ESB_3D.astype(float), np.nanmax(D.ESB_3D.astype(float)) + 1)
    D['bv0'] = -worst(D.BVSE_literal.astype(float), np.nanmax(D.BVSE_literal.astype(float)) + 1)
    sp = lambda a, b: float(pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()))
    def block(d, bvc='bv'):
        d = d.assign(bv=d[bvc])
        rng = np.random.default_rng(SEED_BOOT); g = d.group.to_numpy(); u = np.unique(g); idx = {x: np.where(g == x)[0] for x in u}; a, b = [], []
        for _ in range(B):
            i = np.concatenate([idx[x] for x in rng.choice(u, len(u))]); x = d.iloc[i]
            if x.logsig.nunique() > 1: a.append(sp(x.score, x.logsig)); b.append(sp(x.score, x.logsig) - sp(x.bv, x.logsig))
        k = int(d.fast.sum()); top = d.sort_values('score', ascending=False).head(k); topb = d.sort_values('bv', ascending=False).head(k)
        return {'n': len(d), 'n_fast': k, 'groups': len(u), 'rho MD': sp(d.score, d.logsig), 'rho MD 95%': list(np.percentile(a, [2.5, 97.5])),
                'rho -BVSE': sp(d.bv, d.logsig), 'rho -ESB': sp(d.es, d.logsig), 'MD - BVSE': sp(d.score, d.logsig) - sp(d.bv, d.logsig),
                'MD - BVSE 95%': list(np.percentile(b, [2.5, 97.5])), f'P@{k} MD': float(top.fast.mean()), f'P@{k} BVSE': float(topb.fast.mean())}
    out = {'n_records': len(R), 'n_md_done': int(len(D)), 'bvse_failed_or_nonpercolating': int(D.BVSE.isna().sum()),
           'md_error_runs': int(D.md_errors.sum()), 'primary (all USMNet)': block(D)}
    out['primary (all USMNet)']['PASS (MD - BVSE lo > 0)'] = bool(out['primary (all USMNet)']['MD - BVSE 95%'][0] > 0)
    out['sensitivity: without perovskite family'] = block(D[~D.perovskite_family])
    out['sensitivity: BVSE as pre-registered (BVAnalyzer, failures worst)'] = block(D, 'bv0')
    out['bvse_literal_failed'] = int(D.BVSE_literal.isna().sum())
    for c in ['sulfide / thioanion', 'oxide / oxyanion', 'halide (no O/S)']:
        d = D[D.chem == c]
        if len(d) >= 10: out[f'class {c}'] = block(d)
    (OUT/'summary.json').write_text(json.dumps(out, indent=1, default=float))
    D.drop(columns=['bv', 'es', 'bv0']).to_csv(OUT/'results_table.csv', index=False); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'prep': prep, 'worker': worker, 'bvse': bvse, 'bvse_fix': bvse_fix, 'report': report}[sys.argv[1]]()
