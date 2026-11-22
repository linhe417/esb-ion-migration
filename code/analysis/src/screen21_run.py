"""Round 21 screening batch (pre-registered: experiments/screen21/protocol.md).
Run (project root): experiments/dd_venv/bin/python -I -W ignore src/screen21_run.py esb|dd [workers]
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from pymatgen.core import Structure
import dd_fast
from s4_struct_run import c2_structure

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/screen21'
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()


def esb_job(mid):
    out = OUT/'esb'/f'{mid}.json'
    if out.exists(): return
    t0 = time.time(); rec = {'material_id': mid}
    try: rec.update(c2_structure(Structure.from_file(str(OUT/'cif'/f'{mid}.cif')), 'Li', CUT))
    except Exception as e: rec['error'] = repr(e)
    rec['seconds'] = time.time() - t0; tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


def dd_job(mid):
    out = OUT/'dd'/f'{mid}.json'
    if out.exists(): return
    t0 = time.time(); rec = {'material_id': mid}
    try:
        r = dd_fast.run(str(OUT/'cif'/f'{mid}.cif'), 'Li'); dp = {int(k): v for k, v in r['dim_path'].items()}
        rec.update(dd_3D=dp.get(3), dd_2D=dp.get(2), dd_1D=dp.get(1), status=r['status'])
    except Exception as e: rec['error'] = repr(e)
    rec['seconds'] = time.time() - t0; tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


if __name__ == '__main__':
    mode = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    (OUT/mode).mkdir(parents=True, exist_ok=True)
    if mode == 'esb':
        ids = pd.read_csv(OUT/'pool.csv').material_id.tolist(); fn = esb_job
    else:
        ids = json.loads((OUT/'dd_targets.json').read_text()); fn = dd_job
    with Pool(w, maxtasksperchild=10) as p:
        for _ in p.imap_unordered(fn, ids): pass
