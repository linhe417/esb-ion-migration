"""Round 22 (pre-registered: experiments/em22/protocol.md), dd_venv part.
  experiments/dd_venv/bin/python -I -W ignore src/em22_run.py prepare     # entries.csv, oxidation.json, pristine CIFs
  experiments/dd_venv/bin/python -I -W ignore src/em22_run.py dd [workers] # authors' dd_fast with pair bookkeeping
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dd_fast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/em22'
SRC = ROOT/'data/external/em_dataset/EM-COMPLETE-DATASET-WITH-METADATA.json'
INTERCALANTS = {'Li', 'Na', 'K', 'Mg', 'Ca', 'Zn', 'Al', 'Rb', 'Sr'}
MAIN = {'Li', 'Na', 'K', 'Mg'}


def frac_of(s):
    L = np.array(s['lattice_mat'], float); X = np.array(s['coords'], float)
    cart = s['cartesian'] in (True, 'True', 'true')
    return L, (X @ np.linalg.inv(L) if cart else X), list(s['elements'])


def geometry(e):
    """Mover index, IS/FS fractional positions and checks (NEB IS frame)."""
    L, f0, el = frac_of(e['structure_ini']); L1, f1, el1 = frac_of(e['structure_fin'])
    if el != el1: return {'reason': 'element lists differ'}
    df = f1 - f0; df -= np.round(df); disp = np.linalg.norm(df @ L, axis=1)
    k = int(np.argmax(disp)); other = float(np.delete(disp, k).max()) if len(disp) > 1 else 0.0
    r = {'k': k, 'ion': el[k], 'hop_A': float(disp[k]), 'max_other_disp_A': other, 'n_atoms': len(el), 'L': L, 'f0': f0, 'el': el,
         'x1f': f0[k] + df[k]}
    if el[k] not in INTERCALANTS: r['reason'] = f'mover {el[k]} not an intercalant'
    elif disp[k] < 0.5: r['reason'] = 'mover displacement < 0.5 Å'
    elif other >= 1.5: r['reason'] = 'other atoms move ≥ 1.5 Å (possible reordering)'
    else:
        d = (f0 - r['x1f']); d -= np.round(d); dist = np.linalg.norm(d @ L, axis=1); dist[k] = np.inf
        r['dest_min_dist_A'] = float(dist.min())
        if dist.min() < 1.0: r['reason'] = 'destination occupied in IS'
    return r


def prepare():
    import ase.io
    import pandas as pd
    from ase import Atoms
    from pymatgen.core import Composition
    (OUT/'pristine_cif').mkdir(parents=True, exist_ok=True)
    data = json.loads(SRC.read_text()); rows, oxi, jobs = [], {}, {}
    for e in data:
        g = geometry(e); jid = int(e['jid'])
        row = {'jid': jid, 'sys_name': e['sys_name'], 'formula': e['formula'], 'crystal_class': e['crystal_class'], 'space_group': e['space_group'],
               'XC': e['XC'], 'target': float(e['target'])}
        row.update({k: g[k] for k in ['ion', 'hop_A', 'max_other_disp_A', 'n_atoms', 'dest_min_dist_A', 'reason'] if k in g})
        if 'reason' not in g:
            el = g['el'] + [g['ion']]; f = np.vstack([g['f0'], g['x1f'][None]]) % 1.0
            comp = Composition({x: el.count(x) for x in set(el)})
            row['pristine_formula'] = comp.formula.replace(' ', '')
            try: oxi[str(jid)] = {k: float(v) for k, v in dd_fast._oxidation_dict_fast(comp).items()}
            except Exception as ex: row['reason'] = f'oxidation failed: {ex!r}'
            if 'reason' not in row:
                ase.io.write(OUT/'pristine_cif'/f'{jid}.cif', Atoms(symbols=el, scaled_positions=f, cell=g['L'], pbc=True), format='cif')
                if g['ion'] in MAIN: jobs[str(jid)] = g['ion']
        rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(OUT/'entries.csv', index=False)
    (OUT/'oxidation.json').write_text(json.dumps(oxi)); (OUT/'dd_jobs.json').write_text(json.dumps(jobs))
    ok = T[T.reason.isna()] if 'reason' in T else T
    print(len(T), 'entries |', len(ok), 'usable |', ok.ion.value_counts().to_dict(), '| dd jobs', len(jobs))
    if 'reason' in T: print(T.reason.value_counts().to_dict())


def dd_job(a):
    jid, ion = a
    out = OUT/'dd'/f'{jid}.json'
    if out.exists(): return
    t0 = time.time()
    try: r = dd_fast.run(str(OUT/'pristine_cif'/f'{jid}.cif'), ion); r['ion'] = ion
    except Exception as ex: r = {'status': 'error', 'error': repr(ex), 'ion': ion}
    r['seconds'] = time.time() - t0
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(r, default=float)); tmp.replace(out)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare': prepare()
    else:
        (OUT/'dd').mkdir(parents=True, exist_ok=True)
        jobs = sorted(json.loads((OUT/'dd_jobs.json').read_text()).items(), key=lambda t: os.path.getsize(OUT/'pristine_cif'/f'{t[0]}.cif'))
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 5, maxtasksperchild=5) as p:
            for _ in p.imap_unordered(dd_job, jobs): pass
