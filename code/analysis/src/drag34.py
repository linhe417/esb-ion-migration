"""Round 34 step 1 (pre-registered: experiments/drag34/protocol.md): ESB-guided CHGNet drag barriers on LiTraj paths.
  MD_THREADS=1 experiments/sim_venv/bin/python -W ignore -m src.drag34 worker      (several in parallel)
  experiments/sim_venv/bin/python -W ignore -m src.drag34 analyse
"""
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from .common import ROOT
from .c2_fast import _offsets
from .litraj_io import read_frames, mover

OUT = ROOT/'experiments/drag34'; RES = OUT/'results'; ZIP = ROOT/'data/external/litraj/nebDFT2k.zip'
FMAX, STEPS = 0.05, 400
SEED_BOOT, B = 64401, 2000


def take_lock(p):
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return True
    except FileExistsError:
        try: os.kill(int(p.read_text() or 0), 0); return False
        except (ProcessLookupError, ValueError): p.write_text(str(os.getpid())); return True


def geometry(edge):
    """Same geometry as novel30.litraj_both: DFT-relaxed endpoints, mover k from the init trajectory."""
    z = zipfile.ZipFile(ZIP)
    init = read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode()); rel = read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
    lat = init[0][0]; k, _, _ = mover(init); sp = rel[0][1]
    p0 = rel[0][2]; d = (rel[-1][2] - p0) @ np.linalg.inv(lat); d -= np.round(d); p1 = p0 + d @ lat
    return lat, sp, p0, p1, k


def relax(atoms, calc, fix=None):
    from ase.optimize import FIRE
    atoms.calc = calc
    if fix is not None: atoms.set_constraint(fix)
    opt = FIRE(atoms, logfile=None); conv = opt.run(fmax=FMAX, steps=STEPS)
    return float(atoms.get_potential_energy()), int(opt.nsteps), bool(conv)


def run_path(row, calc):
    from ase import Atoms
    from ase.constraints import FixedPlane
    lat, sp, p0, p1, k = geometry(row.edge_id); t0 = time.time()
    H = p1[k] - p0[k]; u = H/np.linalg.norm(H); off = _offsets(u)
    pts = p0 + row.s_star*(p1 - p0); pts[k] = p0[k] + row.s_star*H + off[int(row.off_idx)]
    mk = lambda pos: Atoms(symbols=list(sp), positions=pos, cell=lat, pbc=True)
    # single points (fastest variant): DFT endpoints and the unrelaxed ESB transition-state guess
    sp_e = {}
    for nm, pos in [('IS', p0), ('FS', p1), ('TS', pts)]:
        a = mk(pos); a.calc = calc; sp_e[nm] = float(a.get_potential_energy())
    eIS, nIS, cIS = relax(mk(p0), calc); eFS, nFS, cFS = relax(mk(p1), calc)
    eTS, nTS, cTS = relax(mk(pts), calc, FixedPlane(k, u))
    return {'edge_id': row.edge_id, 'n_atoms': len(sp), 'E_IS': eIS, 'E_FS': eFS, 'E_TS': eTS, 'steps': [nIS, nFS, nTS], 'converged': [cIS, cFS, cTS],
            'drag': eTS - min(eIS, eFS), 'single_point': sp_e['TS'] - min(sp_e['IS'], sp_e['FS']), 'sp': sp_e, 'seconds': time.time() - t0}


def worker():
    import torch
    torch.set_num_threads(int(os.environ.get('MD_THREADS', 1)))
    from chgnet.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    calc = CHGNetCalculator(model=CHGNet.load(use_device='cpu', verbose=False), use_device='cpu')
    P = pd.read_csv(OUT/'paths.csv'); RES.mkdir(parents=True, exist_ok=True); lock = OUT/'locks'; lock.mkdir(exist_ok=True)
    order = P.assign(o=P.chem.map({'halide': 0, 'sulfide': 1, 'oxide': 2})).sort_values(['o', 'edge_id'])
    for row in order.itertuples():
        f = RES/f'{row.edge_id}.json'
        if f.exists() or (RES/f'{row.edge_id}.error').exists() or not take_lock(lock/f'{row.edge_id}.lock'): continue
        try:
            r = run_path(row, calc); f.write_text(json.dumps(r, indent=1))
            print(f"{time.strftime('%H:%M')} {row.chem:7s} {row.edge_id}: drag {r['drag']:.3f} sp {r['single_point']:.3f} dft {row.em_dft:.3f} "
                  f"| {r['n_atoms']} atoms {r['seconds']:.0f} s conv {r['converged']}", flush=True)
        except Exception as ex:
            (RES/f'{row.edge_id}.error').write_text(repr(ex)); print(row.edge_id, 'ERROR', repr(ex), flush=True)


def analyse():
    P = pd.read_csv(OUT/'paths.csv'); R = []
    for row in P.itertuples():
        f = RES/f'{row.edge_id}.json'
        if f.exists(): R.append(json.loads(f.read_text()))
    D = P.merge(pd.DataFrame(R)[['edge_id', 'drag', 'single_point', 'seconds', 'converged']], on='edge_id')
    sp = lambda a, b: float(pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()))
    rng = np.random.default_rng(SEED_BOOT)
    def boot(d, fn):
        g = d.material_id.to_numpy(); u = np.unique(g); idx = {x: np.where(g == x)[0] for x in u}; v = []
        for _ in range(B):
            i = np.concatenate([idx[x] for x in rng.choice(u, len(u))]); v.append(fn(d.iloc[i]))
        return list(np.nanpercentile(v, [2.5, 97.5]))
    out = {'n_done': len(D), 'n_planned': len(P), 'mean seconds per path': float(D.seconds.mean()),
           'all three relaxations converged': int(D.converged.map(all).sum()), 'per_class': {}}
    for c, d in [('halide', D[D.chem == 'halide']), ('sulfide', D[D.chem == 'sulfide']), ('oxide', D[D.chem == 'oxide']),
                 ('soft (halide+sulfide)', D[D.chem.isin(['halide', 'sulfide'])]), ('all', D)]:
        if len(d) < 5: continue
        o = {'n': len(d)}
        for m in ['drag', 'single_point', 'I1', 'em_bvse']:
            o[f'rho {m}'] = sp(d[m], d.em_dft)
        o['MAE drag (eV)'] = float((d.drag - d.em_dft).abs().mean()); o['slope drag vs dft'] = float(np.polyfit(d.em_dft, d.drag, 1)[0])
        o['MAE single point (eV)'] = float((d.single_point - d.em_dft).abs().mean())
        if c in ('soft (halide+sulfide)', 'halide', 'sulfide'):
            o['drag - BVSE 95%'] = boot(d, lambda x: sp(x.drag, x.em_dft) - sp(x.em_bvse, x.em_dft))
            o['drag - I1 95%'] = boot(d, lambda x: sp(x.drag, x.em_dft) - sp(x.I1, x.em_dft))
        out['per_class'][c] = o
    h = out['per_class'].get('halide', {}); out['PRIMARY halide rho(drag) >= 0.80'] = bool(h.get('rho drag', 0) >= 0.80) if h.get('n', 0) == 77 else 'incomplete'
    (OUT/'summary.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'worker': worker, 'analyse': analyse}[sys.argv[1]]()
