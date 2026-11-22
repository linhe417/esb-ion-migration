"""Round 33: LiFlow as a fast MD surrogate (pre-registered in experiments/discover33/protocol.md, section "LiFlow 快速 MD 替代模型的检验").
  experiments/sim_venv/bin/python -W ignore -m src.liflow33 prep          # export CHGNet-relaxed structures to extxyz + manifest
  experiments/liflow_venv/bin/python -W ignore -m src.liflow33 run   (x4) # LiFlow runs, self-consistent Li prior
  experiments/sim_venv/bin/python -W ignore -m src.liflow33 report
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D33 = ROOT/'experiments/discover33'; MD = D33/'md'; OUT = D33/'liflow'; ST = OUT/'structs'
TEMPS, SEEDS, PRIOR_SWITCH = [600, 800, 1000], [1, 2, 3], 0.1      # MSD/t threshold in A^2/ps (authors' label definition)
NODIFF_A2, FRAME_MELT = 1.0, 0.1
DEFECT = {'mp-985585', 'mp-767402'}                                 # Li3OCl, LiLaTi2O6: excluded a priori from the primary analysis
CANDS = ['mp-753546', 'mp-756811', 'mp-28122', 'mp-768197']
SEED_BOOT, B = 64000, 2000


def prep():
    import pandas as pd
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.core import Structure
    import ase.io
    sv = pd.read_csv(D33/'static_validation.csv'); sl = pd.read_csv(D33/'shortlist_all.csv')
    arr = json.loads((D33/'arr_summary.json').read_text())['compounds']
    val = json.loads((D33/'val33_selection.json').read_text())['compounds']
    rows = []
    def static(mid):
        r = sv[sv.mids.astype(str).str.split(',').apply(lambda L: mid in L)]
        if len(r): return float(r.iloc[0].BVSE_E3D), float(r.iloc[0].ESB_3D), r.iloc[0].chem
        r = sl[sl.material_id == mid].iloc[0]; return float(r.BVSE_E3D), float(r.C2_3D), r.chem
    for name, v in arr.items():
        bv, es, ch = static(v['mid'])
        rows.append({'mid': v['mid'], 'name': name, 'set': 'val1', 'logsig': v['exp_log_sigma'], 'fast': v['exp_log_sigma'] >= -4,
                     'chem': ch, 'BVSE_E3D': bv, 'ESB_3D': es})
    for c in val:
        rows.append({'mid': c['mid'], 'name': c['name'], 'set': 'val2', 'logsig': c['logsig'], 'fast': c['fast'], 'chem': c['chem'],
                     'BVSE_E3D': c['BVSE_E3D'], 'ESB_3D': c['ESB_3D']})
    for m in CANDS:
        bv, es, ch = static(m); rows.append({'mid': m, 'name': sl[sl.material_id == m].iloc[0].red, 'set': 'candidate', 'logsig': None,
                                            'fast': None, 'chem': ch, 'BVSE_E3D': bv, 'ESB_3D': es})
    ST.mkdir(parents=True, exist_ok=True)
    for r in rows:
        s = Structure.from_dict(json.loads((MD/'relaxed'/f"{r['mid']}.json").read_text())['structure'])
        ase.io.write(ST/f"{r['mid']}.extxyz", AseAtomsAdaptor.get_atoms(s)); r['defect_flag'] = r['mid'] in DEFECT
    (OUT/'manifest.json').write_text(json.dumps(rows, indent=1)); print(len(rows), 'structures exported')


def take_lock(p):
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return True
    except FileExistsError:
        try: os.kill(int(p.read_text() or 0), 0); return False
        except (ProcessLookupError, ValueError): p.write_text(str(os.getpid())); return True


def run():
    import ase.io
    from . import liflow_run as L
    P, C = L.load('P_universal'), L.load('C_universal')
    elem = np.load(L.VEND/'element_index/data__LGPS__element_index.npy', allow_pickle=False)
    rows = json.loads((OUT/'manifest.json').read_text()); lock = OUT/'locks'; lock.mkdir(exist_ok=True)
    jobs = [(r['mid'], T) for r in rows for T in TEMPS]
    for mid, T in jobs:
        f = OUT/f'{mid}_{T}.json'
        if f.exists() or not take_lock(lock/f'{mid}_{T}.lock'): continue
        t0 = time.time(); at, reps = L.supercell(ase.io.read(ST/f'{mid}.extxyz'))
        def batch(pl): return [L.simulate(P, C, elem, at, float(T), pl, 0, s) for s in SEEDS]
        r0 = batch(0); m0 = float(np.mean([x['msd_t_Li_A2_per_ps'] for x in r0])); chosen, rc = 0, r0
        r1 = None
        if m0 >= PRIOR_SWITCH: r1 = batch(1); chosen, rc = 1, r1
        res = {'mid': mid, 'T': T, 'atoms': len(at), 'reps': reps, 'n_Li': int((at.numbers == 3).sum()), 'volume_A3': float(at.get_volume()),
               'prior0': r0, 'prior0_mean_msd_t_Li': m0, 'prior1': r1, 'chosen_prior_Li': chosen,
               'msd_Li_A2': float(np.mean([x['msd_Li_A2'] for x in rc])), 'msd_frame_A2': float(np.mean([x['msd_frame_A2'] for x in rc])),
               'msd_t_frame': float(np.mean([x['msd_t_frame_A2_per_ps'] for x in rc])), 'ps': float(rc[0]['steps_done']), 'seconds': time.time() - t0}
        f.write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M')} {mid} {T} K prior {chosen} msdLi {res['msd_Li_A2']:.2f} msdFr {res['msd_frame_A2']:.2f} "
              f"| {len(at)} atoms {res['seconds']:.0f} s", flush=True)


def fit(mid):
    KB, Q = 8.617333e-5, 1.602177e-19; pts, per = [], {}
    for T in TEMPS:
        p = OUT/f'{mid}_{T}.json'
        if not p.exists(): per[T] = None; continue
        r = json.loads(p.read_text()); D = r['msd_Li_A2']/(6*r['ps'])*1e-4         # A^2/ps -> cm^2/s
        melted = r['msd_t_frame'] >= FRAME_MELT; ok = (not melted) and r['msd_Li_A2'] >= NODIFF_A2 and D > 0
        per[T] = {'D': D, 'msd_Li': r['msd_Li_A2'], 'prior': r['chosen_prior_Li'], 'melted': melted, 'valid': ok, 'seconds': r['seconds']}
        if ok: pts.append((T, D, r['n_Li']/r['volume_A3']*1e24))
    out = {'per_T': per, 'n_valid': len(pts), 'fitted': False}
    if len(pts) >= 2:
        T, D, n = map(np.array, zip(*pts)); b, a = np.polyfit(1/(KB*T), np.log(D), 1); Ea = -b; out['Ea_eV'] = float(Ea)
        if Ea > 0:
            D300 = math.exp(a - Ea/(KB*300)); out.update({'fitted': True, 'log_sigma_RT': math.log10(n.mean()*Q**2*D300/(1.380649e-23*300))})
    Dmax = max([p[1] for p in pts], default=0.0)
    out['score'] = out['log_sigma_RT'] if out['fitted'] else -100 + 10*len(pts) + (math.log10(Dmax) if Dmax > 0 else -50)
    return out


def report():
    import pandas as pd
    rows = json.loads((OUT/'manifest.json').read_text())
    md = {k: v['score'] for k, v in json.loads((D33/'arr_summary.json').read_text())['compounds'].items()}
    md.update({k: v['score'] for k, v in json.loads((D33/'arr_summary.json').read_text())['candidates'].items()})
    if (D33/'val33_summary.json').exists():
        md.update({c['name']: c['score'] for c in json.loads((D33/'val33_summary.json').read_text())['compounds']})
    for r in rows: r.update(fit(r['mid'])); r['chgnet_score'] = md.get(r['name'])
    sp = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))
    def block(sub):
        y = np.array([r['logsig'] for r in sub]); s = np.array([r['score'] for r in sub]); bv = -np.array([r['BVSE_E3D'] for r in sub])
        fast = np.array([r['fast'] for r in sub]); rng = np.random.default_rng(SEED_BOOT); a, d = [], []
        for _ in range(B):
            i = rng.integers(0, len(y), len(y))
            if np.ptp(y[i]) > 0 and np.ptp(s[i]) > 0 and np.ptp(bv[i]) > 0: a.append(sp(s[i], y[i])); d.append(sp(s[i], y[i]) - sp(bv[i], y[i]))
        k = int(fast.sum())
        o = {'n': len(y), 'n_fast': k, 'rho LiFlow': sp(s, y), 'rho LiFlow 95%': list(np.percentile(a, [2.5, 97.5])), 'rho -BVSE': sp(bv, y),
             'LiFlow - BVSE': sp(s, y) - sp(bv, y), 'LiFlow - BVSE 95%': list(np.percentile(d, [2.5, 97.5])),
             f'P@{k} LiFlow': int(fast[np.argsort(-s)[:k]].sum()), f'P@{k} BVSE': int(fast[np.argsort(-bv)[:k]].sum())}
        cs = [(r['score'], r['chgnet_score']) for r in sub if r['chgnet_score'] is not None]
        if len(cs) > 3: o['rho(LiFlow, CHGNet MD score)'] = sp(*map(np.array, zip(*cs))); o['n with CHGNet'] = len(cs)
        return o
    val = [r for r in rows if r['set'] != 'candidate']; main = [r for r in val if not r['defect_flag']]
    out = {'primary (29, defect-flagged excluded)': block(main), 'soft-anion subset': block([r for r in main if r['chem'] in ('sulfide', 'halide')]),
           'all 31': block(val)}
    out['primary (29, defect-flagged excluded)']['passed (lo > 0)'] = bool(out['primary (29, defect-flagged excluded)']['rho LiFlow 95%'][0] > 0)
    secs = [v['seconds'] for r in rows for v in r['per_T'].values() if v]; out['mean seconds per (structure, T)'] = float(np.mean(secs)) if secs else None
    out['compounds'] = rows
    (D33/'liflow33_summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(f"{'compound':14s} {'set':9s} {'exp':>6s} {'pred':>6s} {'Ea':>5s} priors      valid T")
    for r in sorted(rows, key=lambda r: -(r['logsig'] if r['logsig'] is not None else 99)):
        pr = [r['per_T'][T]['prior'] if r['per_T'].get(T) else '-' for T in TEMPS]
        print(f"{r['name']:14s} {r['set']:9s} {'' if r['logsig'] is None else format(r['logsig'], '6.2f'):>6s} {r.get('log_sigma_RT', float('nan')):6.2f} "
              f"{r.get('Ea_eV', float('nan')):5.2f} {pr}  {[T for T in TEMPS if r['per_T'].get(T) and r['per_T'][T]['valid']]}"
              + ('  (defect-flagged)' if r['defect_flag'] else ''))
    print(json.dumps({k: v for k, v in out.items() if k != 'compounds'}, indent=1, default=float))


if __name__ == '__main__':
    {'prep': prep, 'run': run, 'report': report}[sys.argv[1]]()
