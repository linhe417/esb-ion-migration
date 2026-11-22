"""Round 33 independent replication of multi-temperature mini MD (pre-registered in experiments/discover33/protocol.md,
section "独立复核：多温度迷你 MD 在新化合物上").
  experiments/sim_venv/bin/python -W ignore -m src.val33 select     # sampling + polymorph choice (CHGNet relaxations)
  MD_THREADS=2 experiments/sim_venv/bin/python -W ignore -m src.val33 worker   (x2)
  experiments/sim_venv/bin/python -W ignore -m src.val33 report
Eligibility cap "6 A supercell <= 120 atoms" is applied to the smallest listed polymorph of each formula.
"""
import json
import math
import sys
import time

import numpy as np
import pandas as pd

from . import md33 as M
from .common import ROOT

SV = ROOT/'experiments/discover33/static_validation.csv'
SEL = M.OUT.parent/'val33_selection.json'
USED = set(M.ARR_VAL) | {'mp-9059', 'mp-753546', 'mp-756811', 'mp-28122', 'mp-768197', 'mp-1029592', 'mp-768747'}
DEFECT = {'mp-767402'}                     # LiLaTi2O6 (LLTO family, A-site-vacancy mediated) -> secondary analysis only
SOFT = {'sulfide', 'halide'}
MAIN_T, LOW_T = [700, 850, 1000], [600, 500]
SEED_SAMPLE, SEED_BOOT, B = 63900, 63901, 2000


def atoms6(mid):
    from pymatgen.core import Structure
    s = Structure.from_file(M.CIF/f'{mid}.cif'); return len(s)*int(np.prod(M.supercell_mult(s.lattice, M.MINI_WIDTH)))


def select():
    d = pd.read_csv(SV); d['L'] = d.mids.astype(str).str.split(',')
    d = d[~d.L.apply(lambda L: any(m in USED for m in L))].sort_values('red').reset_index(drop=True)
    d['n6'] = d.L.apply(lambda L: min(atoms6(m) for m in L))
    fast = d[d.fast]; slow = d[~d.fast & (d.n6 <= 120)]
    rng = np.random.default_rng(SEED_SAMPLE)
    soft = slow[slow.chem.isin(SOFT)]; hard = slow[~slow.chem.isin(SOFT)]
    pick = pd.concat([fast, soft.iloc[np.sort(rng.choice(len(soft), 6, replace=False))],
                      hard.iloc[np.sort(rng.choice(len(hard), 6, replace=False))]])
    from chgnet.model import CHGNet
    M.setup_torch(); model = CHGNet.load(use_device='cpu', verbose=False); rows = []
    for _, r in pick.iterrows():
        e = {}
        for m in r.L:
            M.NAME[m] = r.red
            if len(r.L) > 1:
                _, info = M.relaxed(m, model); e[m] = info.get('e_per_atom')
        mid = min(e, key=e.get) if e else r.L[0]
        rows.append({'mid': mid, 'name': r.red, 'logsig': float(r.logsig), 'fast': bool(r.fast), 'chem': r.chem,
                     'ESB_3D': float(r.ESB_3D), 'BVSE_E3D': float(r.BVSE_E3D), 'defect_flag': mid in DEFECT or any(m in DEFECT for m in r.L),
                     'polymorph_e_per_atom': e, 'n6_min': int(r.n6)})
        print(f"{r.red:14s} {r.chem:8s} logσ {r.logsig:7.2f} fast {r.fast!s:5s} -> {mid}  {e if e else ''}", flush=True)
    SEL.write_text(json.dumps({'rule': 'protocol.md 独立复核', 'compounds': rows,
                               'pool': {'fast': len(fast), 'slow_soft_eligible': len(soft), 'slow_other_eligible': len(hard)}}, indent=1))


def comps():
    C = json.loads(SEL.read_text())['compounds']
    for c in C: M.NAME[c['mid']] = c['name']
    return C


def need_low(mid):
    """Low-temperature top-up rule: <2 valid temperatures and at least one lost to melting -> next lower T."""
    temps = MAIN_T + [T for T in LOW_T if (M.OUT/f'mini_{mid}_{T}.json').exists()]
    if not all((M.OUT/f'mini_{mid}_{T}.json').exists() for T in temps): return None
    f = M.arr_fit(mid, temps)
    if f['n_valid'] >= 2 or not any(v and v['melted_new'] for v in f['per_T'].values()): return None
    for T in LOW_T:
        if T not in temps: return T
    return None


def worker():
    M.setup_torch(); from chgnet.model import CHGNet
    model = CHGNet.load(use_device='cpu', verbose=False); lock = M.OUT/'locks_val'; lock.mkdir(parents=True, exist_ok=True)
    C = comps(); main = [(c['mid'], T) for T in MAIN_T for c in sorted(C, key=lambda c: c['n6_min'])]
    while True:
        todo = [(m, T) for m, T in main if not (M.OUT/f'mini_{m}_{T}.json').exists()]
        todo += [(c['mid'], T) for c in C if (T := need_low(c['mid'])) is not None and not (M.OUT/f"mini_{c['mid']}_{T}.json").exists()]
        if not todo: return
        took = False
        for mid, T in todo:
            if (M.OUT/f'mini_{mid}_{T}.error').exists() or not M.take_lock(lock/f'{mid}_{T}.lock'): continue
            took = True; t = time.time()
            try:
                r = M.run_md(mid, T, model, prod_ps=M.MINI_PROD, eq_ps=M.MINI_EQ, prefix='mini_', width=M.MINI_WIDTH)
                print(f'{time.strftime("%H:%M")} {mid} {M.NAME[mid]} {T} K: D {r["D_cm2_s"]:.2e} msdLi {r["msd_Li_end_A2"]:.2f} '
                      f'msdFW {r["msd_fw_end_A2"]:.2f} nodiff {r["no_diffusion"]} | {r["n_atoms"]} atoms {(time.time() - t)/60:.1f} min', flush=True)
            except Exception as ex:
                (M.OUT/f'mini_{mid}_{T}.error').write_text(repr(ex)); print(mid, T, 'ERROR', repr(ex), flush=True)
            break                                   # re-plan after every run (low-T top-ups depend on finished runs)
        if not took:
            if all((M.OUT/f'mini_{m}_{T}.error').exists() or (lock/f'{m}_{T}.lock').exists() for m, T in todo):
                pending = [(m, T) for m, T in todo if not (M.OUT/f'mini_{m}_{T}.error').exists()]
                if not pending: return
            time.sleep(30)


def report():
    C = comps(); sp = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))
    for c in C:
        temps = MAIN_T + [T for T in LOW_T if (M.OUT/f"mini_{c['mid']}_{T}.json").exists()]
        c['fit'] = M.arr_fit(c['mid'], temps); c['score'] = c['fit']['score']
    def block(sub):
        y = np.array([c['logsig'] for c in sub]); s = np.array([c['score'] for c in sub])
        bv = -np.array([c['BVSE_E3D'] for c in sub]); es = -np.array([c['ESB_3D'] for c in sub]); fast = np.array([c['fast'] for c in sub])
        rng = np.random.default_rng(SEED_BOOT); r_md, d_bv = [], []
        for _ in range(B):
            i = rng.integers(0, len(y), len(y))
            if np.ptp(y[i]) > 0 and np.ptp(s[i]) > 0 and np.ptp(bv[i]) > 0:
                r_md.append(sp(s[i], y[i])); d_bv.append(sp(s[i], y[i]) - sp(bv[i], y[i]))
        k = int(fast.sum()); top = np.argsort(-s)[:k]
        return {'n': len(y), 'n_fast': k, 'rho MD': sp(s, y), 'rho MD 95%': list(np.percentile(r_md, [2.5, 97.5])),
                'rho -BVSE': sp(bv, y), 'rho -ESB': sp(es, y), 'MD - BVSE': sp(s, y) - sp(bv, y), 'MD - BVSE 95%': list(np.percentile(d_bv, [2.5, 97.5])),
                f'P@{k} MD': int(fast[top].sum()), f'P@{k} BVSE': int(fast[np.argsort(-bv)[:k]].sum())}
    main = [c for c in C if not c['defect_flag']]
    out = {'main (primary)': block(main), 'soft-anion subset': block([c for c in main if c['chem'] in SOFT]), 'all incl. defect-flagged': block(C)}
    out['main (primary)']['passed (lo > 0)'] = bool(out['main (primary)']['rho MD 95%'][0] > 0)
    if out['main (primary)']['passed (lo > 0)']:
        prev = json.loads((M.OUT.parent/'arr_summary.json').read_text())
        floors = [v['log_sigma_RT'] for k, v in prev['compounds'].items() if v['exp_log_sigma'] >= -4 and v['fitted'] and k != 'Li3OCl']
        floors += [c['fit']['log_sigma_RT'] for c in main if c['fast'] and c['fit']['fitted']]
        floor = min(floors); out['fast floor (both sets)'] = floor
        out['candidates'] = {k: {'log_sigma_RT': v.get('log_sigma_RT'), 'fitted': v['fitted'],
                                 'recommend': bool(v['fitted'] and v['log_sigma_RT'] >= floor)} for k, v in prev['candidates'].items()}
    out['compounds'] = [{k: c[k] for k in ('name', 'mid', 'chem', 'logsig', 'fast', 'defect_flag', 'BVSE_E3D', 'ESB_3D', 'score')} |
                        {'Ea_eV': c['fit'].get('Ea_eV'), 'log_sigma_RT': c['fit'].get('log_sigma_RT'),
                         'valid_T': [T for T, v in c['fit']['per_T'].items() if v and v['valid']],
                         'per_T': c['fit']['per_T']} for c in C]
    (M.OUT.parent/'val33_summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(f"{'compound':14s} {'chem':8s} {'exp':>6s} {'pred':>6s} {'Ea':>5s}  valid T")
    for c in sorted(C, key=lambda c: -c['logsig']):
        f = c['fit']; print(f"{c['name']:14s} {c['chem']:8s} {c['logsig']:6.2f} {f.get('log_sigma_RT', float('nan')):6.2f} {f.get('Ea_eV', float('nan')):5.2f}  "
                            f"{[T for T, v in f['per_T'].items() if v and v['valid']]}{'  (defect-flagged)' if c['defect_flag'] else ''}")
    print(json.dumps({k: v for k, v in out.items() if k != 'compounds'}, indent=1, default=float))


if __name__ == '__main__':
    {'select': select, 'worker': worker, 'report': report}[sys.argv[1]]()
