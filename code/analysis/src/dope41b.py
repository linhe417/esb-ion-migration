"""Round 41b: fixed-cell (positions-only) CHGNet relaxation variant of round 41 (pre-registered: experiments/dope41/protocol.md, 41b).
  MD_THREADS=2 experiments/sim_venv/bin/python -I -W ignore src/dope41b.py relax
  experiments/dd_venv/bin/python -I -W ignore src/dope41b.py esb [workers]
  experiments/dd_venv/bin/python -I -W ignore src/dope41b.py report     # reads labels; criterion 3 uses p < 0.025
  experiments/dd_venv/bin/python -I -W ignore src/dope41b.py lili       # label-free Li-Li audit of both variants
"""
import json, os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; D41 = ROOT/'experiments/dope41'; FC = D41/'fixedcell'
UNR, REL, ESBD = D41/'unrelaxed', FC/'relaxed', FC/'esb'


def relax():
    import torch
    from pymatgen.core import Structure
    from chgnet.model import CHGNet, StructOptimizer
    torch.set_num_threads(int(os.environ.get('MD_THREADS', 2))); REL.mkdir(parents=True, exist_ok=True)
    opt = StructOptimizer(model=CHGNet.load(use_device='cpu', verbose=False), optimizer_class='FIRE', use_device='cpu')
    items = sorted(json.loads((D41/'items.json').read_text()), key=lambda it: it.get('n_atoms', 0))
    for it in items:
        f = REL/f"{it['id']}.json"
        if f.exists(): continue
        s = Structure.from_dict(json.loads((UNR/f"{it['id']}.json").read_text())); t0 = time.time()
        try:
            r = opt.relax(s, fmax=0.05, steps=300, relax_cell=False, verbose=False)
            fs = r['final_structure']; tr = r['trajectory']; nst = len(tr.energies)
            fmax = float(np.abs(np.array(tr.forces[-1])).max()) if len(tr.forces) else None
            rec = {'structure': fs.as_dict(), 'steps': nst, 'converged': nst < 300, 'fmax_last': fmax, 'E_last_eV_atom': float(tr.energies[-1])/len(fs),
                   'vol_ratio': fs.volume/s.volume, 'seconds': time.time() - t0}
        except Exception as ex: rec = {'error': repr(ex), 'seconds': time.time() - t0}
        tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec)); tmp.replace(f)
        print(it['id'], len(s), 'atoms', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != 'structure'}, flush=True)


def _job(a):                                   # spawn start method: re-point relax40's globals inside each worker
    import relax40 as R
    R.OUT, R.UNR, R.REL, R.ESBD = FC, UNR, REL, ESBD; R._esb_job(a)


def esb(w):
    from multiprocessing import Pool
    ESBD.mkdir(parents=True, exist_ok=True); items = json.loads((D41/'items.json').read_text())
    J = [(it['id'], 'rel') for it in items if (REL/f"{it['id']}.json").exists()]
    with Pool(w, maxtasksperchild=10) as p: list(p.imap_unordered(_job, J))


def report():
    import dope41 as D
    for n in ('items.json', 'dropped.json'): shutil.copy(D41/n, FC/n)
    for p in (D41/'esb').glob('*_unr.json'): shutil.copy(p, ESBD/p.name)      # unrelaxed ESB is identical to round 41
    D.OUT, D.REL, D.ESBD = FC, REL, ESBD; D.report()
    out = json.loads((FC/'results.json').read_text()); E = out['ESB_v1.1 relaxed']
    c = dict(out['criteria']); c.pop('3 perm p<0.05', None); c['3 perm p<0.025 (Bonferroni, 2 variants)'] = E['perm p'] < 0.025
    out['criteria'] = c; out['USEFUL'] = bool(all(c.values())); out['note'] = 'round 41b fixed cell: vol_per_anion relaxed == bond-valence scaled start volume'
    (FC/'results.json').write_text(json.dumps(out, indent=1, default=float)); print('41b criteria', c, 'USEFUL', out['USEFUL'])


def lili():
    from pymatgen.core import Structure
    items = json.loads((D41/'items.json').read_text()); out = {}
    def mn(s):
        li = [i for i, x in enumerate(s) if x.specie.symbol == 'Li']; d = s.distance_matrix[np.ix_(li, li)]; np.fill_diagonal(d, 9); return float(d.min())
    for name, d in (('start', None), ('41 full relax', D41/'relaxed'), ('41b fixed cell', REL)):
        v = []
        for it in items:
            if d is None: s = Structure.from_dict(json.loads((UNR/f"{it['id']}.json").read_text()))
            else:
                f = d/f"{it['id']}.json"
                if not f.exists(): continue
                r = json.loads(f.read_text())
                if 'structure' not in r: continue
                s = Structure.from_dict(r['structure'])
            v.append(mn(s))
        out[name] = {'n': len(v), 'n with Li-Li < 2.0': int(sum(x < 2.0 for x in v)), 'min Li-Li median': float(np.median(v)) if v else None}
    (FC/'lili.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    {'relax': relax, 'esb': lambda: esb(int(sys.argv[2]) if len(sys.argv) > 2 else 2), 'report': report, 'lili': lili}[sys.argv[1]]()
