"""Round 36 pilot (pre-registered: experiments/coop36/protocol.md): multi-Li Metropolis Monte Carlo on the BVSE landscape
with and without Li-Li interactions (frozen framework), compared with BVSE, multi-T MD and experiment on 30 compounds.
  experiments/bvse_venv/bin/python -W ignore -m src.coop36 grids
  experiments/feature_venv/bin/python -W ignore -m src.coop36 mc
  experiments/feature_venv/bin/python -W ignore -m src.coop36 report
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/coop36'; CIF = ROOT/'experiments/screen21/cif'; GRID = OUT/'grids'; MC = OUT/'mc'
TEMPS, N_EQ, N_PROD, REC, DELTA, RCUT, WIDTH = (700, 850, 1000), 2000, 20000, 10, 0.3, 5.0, 10.0
SEED, SEED_BOOT, B, NODIFF = 64950, 64951, 2000, 1.0
KB = 8.617333e-5


def chem_of(name):
    import re
    el = set(re.findall(r'[A-Z][a-z]?', name))
    if el & {'S', 'Se', 'Te'} and 'O' not in el: return 'sulfide'
    if el & {'F', 'Cl', 'Br', 'I'} and not el & {'O', 'S', 'Se'}: return 'halide'
    if 'O' in el: return 'oxide'
    return 'nitride' if 'N' in el else 'other'


def compounds():
    v = json.loads((ROOT/'experiments/discover33/val33_summary.json').read_text())['compounds']
    a = json.loads((ROOT/'experiments/discover33/arr_summary.json').read_text())['compounds']
    rows = [{'mid': r['mid'], 'name': r['name'], 'chem': r['chem'], 'logsig': r['logsig'], 'md': r['score'], 'set': 'val33'} for r in v if not r['defect_flag']]
    rows += [{'mid': r['mid'], 'name': n, 'chem': chem_of(n), 'logsig': r['exp_log_sigma'], 'md': r['score'], 'set': 'arr'} for n, r in a.items()]
    return rows


def grids():
    from pymatgen.core import Structure
    from bvlain import Lain
    from .usmmd34 import formal_oxi
    GRID.mkdir(parents=True, exist_ok=True)
    for r in compounds():
        f = GRID/f"{r['mid']}.npz"
        if f.exists(): continue
        t = time.time(); s = Structure.from_file(CIF/f"{r['mid']}.cif"); ox, why = formal_oxi(s)
        if ox is None: print(r['mid'], r['name'], 'NOT APPLICABLE', why, flush=True); continue
        s.add_oxidation_state_by_element(ox); c = Lain(verbose=False); c.read_structure(s, oxi_check=False)
        data = np.array(c.bvse_distribution(mobile_ion='Li1+', r_cut=10, resolution=0.2, k=100), dtype=np.float64)
        e = c.percolation_barriers(encut=10.0); E3 = e.get('E_3D'); E3 = float(E3) if E3 is not None and np.isfinite(E3) else np.nan
        li = np.array([x.frac_coords for x in s if x.specie.symbol == 'Li'])
        np.savez(f, data=data, cell=s.lattice.matrix, li_frac=li, E_3D=E3, rc_li=float(c.rc_mi), oxi=json.dumps(ox))
        print(f"{r['mid']} {r['name']}: grid {data.shape}, {len(li)} Li, E_3D {E3:.3f} | {time.time() - t:.0f} s", flush=True)


def _kernels():
    import numba

    @numba.njit(cache=True)
    def interp(data, f):
        mx, my, mz = data.shape[0] - 1, data.shape[1] - 1, data.shape[2] - 1      # last grid point duplicates the first
        x, y, z = (f[0] % 1.0)*mx, (f[1] % 1.0)*my, (f[2] % 1.0)*mz
        i, j, k = min(int(x), mx - 1), min(int(y), my - 1), min(int(z), mz - 1); tx, ty, tz = x - i, y - j, z - k
        c00 = data[i, j, k]*(1 - tx) + data[i + 1, j, k]*tx; c10 = data[i, j + 1, k]*(1 - tx) + data[i + 1, j + 1, k]*tx
        c01 = data[i, j, k + 1]*(1 - tx) + data[i + 1, j, k + 1]*tx; c11 = data[i, j + 1, k + 1]*(1 - tx) + data[i + 1, j + 1, k + 1]*tx
        return (c00*(1 - ty) + c10*ty)*(1 - tz) + (c01*(1 - ty) + c11*ty)*tz

    @numba.njit(cache=True)
    def frac(v, inv, mult):
        f = np.empty(3)
        for b in range(3): f[b] = (v[0]*inv[0, b] + v[1]*inv[1, b] + v[2]*inv[2, b])*mult[b]
        return f

    @numba.njit(cache=True)
    def pair(ri, rj, inv, cell, A, rho, rcut):
        d = np.empty(3)
        for b in range(3):
            x = (ri[0] - rj[0])*inv[0, b] + (ri[1] - rj[1])*inv[1, b] + (ri[2] - rj[2])*inv[2, b]; d[b] = x - math.floor(x + 0.5)
        r2 = 0.0
        for b in range(3):
            v = d[0]*cell[0, b] + d[1]*cell[1, b] + d[2]*cell[2, b]; r2 += v*v
        r = math.sqrt(r2)
        if r >= rcut: return 0.0
        return A*math.erfc(r/rho)/max(r, 0.05)

    @numba.njit(cache=True)
    def run(data, mult, cell, inv, pos0, T, n_eq, n_prod, rec, delta, interact, A, rho, rcut, seed):
        np.random.seed(seed); N = pos0.shape[0]; kT = 8.617333e-5*T; pos = pos0.copy(); E = np.empty(N)
        for i in range(N): E[i] = interp(data, frac(pos[i], inv, mult))
        nrec = n_prod//rec + 1; traj = np.empty((nrec, N, 3)); ir = 0; acc = 0; tried = 0
        for sw in range(n_eq + n_prod + 1):
            if sw >= n_eq and (sw - n_eq) % rec == 0: traj[ir] = pos; ir += 1
            if sw == n_eq + n_prod: break
            for _ in range(N):
                i = np.random.randint(N)
                while True:
                    d = (np.random.random(3)*2 - 1)*delta
                    if d[0]**2 + d[1]**2 + d[2]**2 <= delta**2: break
                new = pos[i] + d; En = interp(data, frac(new, inv, mult)); dE = En - E[i]
                if interact:
                    for j in range(N):
                        if j != i: dE += pair(new, pos[j], inv, cell, A, rho, rcut) - pair(pos[i], pos[j], inv, cell, A, rho, rcut)
                tried += 1
                if dE <= 0 or np.random.random() < math.exp(-dE/kT):
                    pos[i] = new; E[i] = En; acc += 1
        return traj, acc/tried
    return run


def msd(traj, dt):
    n = len(traj); maxlag = n//2; lags = np.unique(np.linspace(1, maxlag, 60).astype(int)); origins = np.arange(0, n - maxlag, 10)
    m = np.array([np.mean([np.mean(np.sum((traj[o + L] - traj[o])**2, -1)) for o in origins]) for L in lags]); t = lags*dt
    sel = t >= t[-1]*0.2; slope = np.polyfit(t[sel], m[sel], 1)[0]
    return float(m[-1]), float(max(slope, 0)/6)


def mc():
    run = _kernels(); MC.mkdir(parents=True, exist_ok=True)
    import os
    part, npart = int(os.environ.get('PART', 0)), int(os.environ.get('NPART', 1))
    for idx, r in enumerate(compounds()):
        g = GRID/f"{r['mid']}.npz"; f = MC/f"{r['mid']}.json"
        if idx % npart != part or not g.exists() or f.exists(): continue
        z = np.load(g); cell0 = z['cell']; V = abs(np.linalg.det(cell0)); data = np.clip(z['data'], -1e3, 50.0)   # >50 eV is never visited
        w = [V/np.linalg.norm(np.cross(cell0[(k + 1) % 3], cell0[(k + 2) % 3])) for k in range(3)]
        mult = np.array([max(1, math.ceil(WIDTH/x)) for x in w], dtype=np.float64); cell = cell0*mult[:, None]; inv = np.linalg.inv(cell)
        sh = np.array([(a, b, c) for a in range(int(mult[0])) for b in range(int(mult[1])) for c in range(int(mult[2]))], dtype=float)
        frac_sc = ((z['li_frac'][None] + sh[:, None]).reshape(-1, 3))/mult; pos0 = frac_sc @ cell
        rho = 0.74*2*float(z['rc_li']); A = 14.4*1.0/2.0; nden = len(pos0)/abs(np.linalg.det(cell))
        res = {'mid': r['mid'], 'name': r['name'], 'N_Li': len(pos0), 'mult': mult.tolist(), 'E_3D': float(z['E_3D']), 'rho_screen': rho, 'runs': {}}
        t0 = time.time()
        for variant, inter in [('LiLi', True), ('free', False)]:
            for T in TEMPS:
                traj, accr = run(data, mult, cell, inv, pos0, float(T), N_EQ, N_PROD, REC, DELTA, inter, A, rho, RCUT, SEED + idx)
                end, D = msd(traj, REC)
                res['runs'][f'{variant}_{T}'] = {'msd_end': end, 'D': D, 'acc': float(accr), 'valid': bool(end >= NODIFF and D > 0)}
        for variant in ('LiLi', 'free'):
            pts = [(T, res['runs'][f'{variant}_{T}']['D']) for T in TEMPS if res['runs'][f'{variant}_{T}']['valid']]; o = {'n_valid': len(pts)}
            if len(pts) >= 2:
                T, D = map(np.array, zip(*pts)); b, a = np.polyfit(1/(KB*T), np.log(D), 1); o['Ea'] = float(-b)
                if -b > 0: o['score'] = math.log10(nden*math.exp(a + b/(KB*300)))
            if 'score' not in o:
                Dmax = max([d for _, d in pts], default=0.0); o['score'] = -100 + 10*len(pts) + (math.log10(Dmax) if Dmax > 0 else -50)
            res[variant] = o
        res['seconds'] = time.time() - t0; f.write_text(json.dumps(res, indent=1))
        print(f"{r['mid']} {r['name']:14s} N_Li {len(pos0):4d} | LiLi score {res['LiLi']['score']:8.2f} Ea {res['LiLi'].get('Ea', np.nan):.3f} "
              f"| free score {res['free']['score']:8.2f} Ea {res['free'].get('Ea', np.nan):.3f} | E_3D {res['E_3D']:.3f} | {res['seconds']:.0f} s", flush=True)


def report():
    import pandas as pd
    rows = []
    for r in compounds():
        f = MC/f"{r['mid']}.json"
        if f.exists():
            m = json.loads(f.read_text()); rows.append({**r, 'LiLi': m['LiLi']['score'], 'free': m['free']['score'], 'E_3D': m['E_3D']})
        else: rows.append({**r, 'LiLi': np.nan, 'free': np.nan, 'E_3D': np.nan})
    D = pd.DataFrame(rows); n_missing = int(D.LiLi.isna().sum())
    worst = lambda v: v.fillna(np.nanmin(v) - 1)
    D['bv'] = -D.E_3D.fillna(np.nanmax(D.E_3D) + 1); D['LiLi'] = worst(D.LiLi); D['free'] = worst(D.free)
    sp = lambda a, b: float(pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()))
    def block(d):
        o = {'n': len(d)}
        for c in ['LiLi', 'free', 'bv', 'md']: o[f'rho {c} vs exp'] = sp(d[c], d.logsig)
        for c in ['LiLi', 'free', 'bv']: o[f'rho {c} vs MD'] = sp(d[c], d.md)
        rng = np.random.default_rng(SEED_BOOT); a1, a2, a3 = [], [], []
        for _ in range(B):
            x = d.iloc[rng.integers(0, len(d), len(d))]
            if x.logsig.nunique() < 3: continue
            a1.append(sp(x.LiLi, x.logsig) - sp(x.bv, x.logsig)); a2.append(sp(x.LiLi, x.logsig) - sp(x.free, x.logsig)); a3.append(sp(x.md, x.logsig) - sp(x.bv, x.logsig))
        o['LiLi - BVSE'] = o['rho LiLi vs exp'] - o['rho bv vs exp']; o['LiLi - BVSE 95%'] = list(np.nanpercentile(a1, [2.5, 97.5]))
        o['LiLi - free'] = o['rho LiLi vs exp'] - o['rho free vs exp']; o['LiLi - free 95%'] = list(np.nanpercentile(a2, [2.5, 97.5]))
        o['MD - BVSE 95%'] = list(np.nanpercentile(a3, [2.5, 97.5]))
        return o
    out = {'n_compounds': len(D), 'n_missing (no grid / not applicable)': n_missing, 'all 30': block(D)}
    p = out['all 30']; out['criterion 1 (LiLi - BVSE >= 0.10)'] = bool(p['LiLi - BVSE'] >= 0.10); out['criterion 2 (LiLi - free >= 0.05)'] = bool(p['LiLi - free'] >= 0.05)
    out['USEFUL (both)'] = out['criterion 1 (LiLi - BVSE >= 0.10)'] and out['criterion 2 (LiLi - free >= 0.05)']
    soft = D[D.chem.isin(['sulfide', 'halide'])]; hard = D[~D.chem.isin(['sulfide', 'halide'])]
    out['exploratory: soft (sulfide+halide)'] = block(soft) if len(soft) >= 8 else None; out['exploratory: other'] = block(hard) if len(hard) >= 8 else None
    (OUT/'summary.json').write_text(json.dumps(out, indent=1, default=float)); D.to_csv(OUT/'results_table.csv', index=False)
    print(json.dumps(out, indent=1, default=float))
    print(D[['name', 'chem', 'logsig', 'md', 'LiLi', 'free', 'E_3D']].sort_values('logsig', ascending=False).to_string(index=False))


if __name__ == '__main__':
    {'grids': grids, 'mc': mc, 'report': report}[sys.argv[1]]()
