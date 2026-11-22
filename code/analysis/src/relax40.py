"""Round 40 gate: does CHGNet relaxation make doping / disorder visible to ESB? (pre-registered: experiments/relax40/protocol.md)
  experiments/dd_venv/bin/python -I -W ignore src/relax40.py prep        # build the 30 unrelaxed structures (dd_venv)
  MD_THREADS=2 experiments/sim_venv/bin/python -I -W ignore src/relax40.py relax   # CHGNet relax (sim_venv)
  experiments/dd_venv/bin/python -I -W ignore src/relax40.py esb [workers]
  experiments/dd_venv/bin/python -I -W ignore src/relax40.py gate
No conductivity label is read anywhere in this file.
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/relax40'
UNR, REL, ESBD = OUT/'unrelaxed', OUT/'relaxed', OUT/'esb'
DOPE_SERIES = [5, 10, 12, 138]; DIS = ['usm-27', 'usm-71', 'usm-16']; SEED_V = 65000; NROT = 4; SEED_ROT = 65101


def prep():
    import pandas as pd
    import dope37 as D7, disorder39 as Z
    UNR.mkdir(parents=True, exist_ok=True); C = json.loads((ROOT/'experiments/dope37/comps.json').read_text()); items = []
    for g in DOPE_SERIES:
        P = C[str(g)][0]; s = D7.load(P['rep_name']); (UNR/f'd{g}_p.json').write_text(json.dumps(s.as_dict())); items.append({'id': f'd{g}_p', 'kind': 'dope_parent', 'g': g})
        for t in range(1, len(C[str(g)])):
            v, info = D7.build(P['rep'], P['rep_name'], C[str(g)][t]['composition'], SEED_V)
            if v is None: print('not built', g, t, info); continue
            (UNR/f'd{g}_t{t}.json').write_text(json.dumps(v.as_dict())); items.append({'id': f'd{g}_t{t}', 'kind': 'dope_target', 'g': g, 'parent': f'd{g}_p', 'n_atoms': len(v)})
    S = pd.read_csv(ROOT/'experiments/disorder39/survey.csv'); S['num'] = S.mid.str.split('-').str[1].astype(int)
    inzr = S[S.mixed.fillna('').str.contains('In/Zr')].sort_values('num').mid.iloc[0]; M = {r['mid']: r for r in json.loads(Z.MAN.read_text())}
    for mid in DIS + [inzr]:
        s = D7.load(M[mid]['name'])
        for k in range(4):
            v = s if k == 0 else Z.decorations(s, Z.SEED0 + k); (UNR/f'x{mid}_{k}.json').write_text(json.dumps(v.as_dict()))
            items.append({'id': f'x{mid}_{k}', 'kind': 'disorder', 'mid': mid, 'k': k, 'n_atoms': len(v)})
    (OUT/'items.json').write_text(json.dumps(items, indent=1)); print(len(items), 'structures; In/Zr record:', inzr)


def relax():
    import torch
    from pymatgen.core import Structure
    from chgnet.model import CHGNet, StructOptimizer
    torch.set_num_threads(int(os.environ.get('MD_THREADS', 2))); REL.mkdir(parents=True, exist_ok=True)
    opt = StructOptimizer(model=CHGNet.load(use_device='cpu', verbose=False), optimizer_class='FIRE', use_device='cpu')
    items = json.loads((OUT/'items.json').read_text()); items = sorted(items, key=lambda it: it.get('n_atoms', 0))
    for it in items:
        f = REL/f"{it['id']}.json"
        if f.exists(): continue
        s = Structure.from_dict(json.loads((UNR/f"{it['id']}.json").read_text())); t0 = time.time()
        try:
            r = opt.relax(s, fmax=0.05, steps=300, relax_cell=True, ase_filter='FrechetCellFilter', verbose=False)
            fs = r['final_structure']; tr = r['trajectory']; nst = len(tr.energies)
            fmax = float(np.abs(np.array(tr.forces[-1])).max()) if len(tr.forces) else None
            rec = {'structure': fs.as_dict(), 'steps': nst, 'converged': nst < 300, 'fmax_last': fmax, 'E_last_eV_atom': float(tr.energies[-1])/len(fs),
                   'vol_ratio': fs.volume/s.volume, 'seconds': time.time() - t0}
        except Exception as ex: rec = {'error': repr(ex), 'seconds': time.time() - t0}
        tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(rec)); tmp.replace(f)
        print(it['id'], len(s), 'atoms', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != 'structure'}, flush=True)


def _esb_job(a):
    from pymatgen.core import Structure, Lattice
    from scipy.spatial.transform import Rotation
    import dope37 as D7
    from s4_struct_run import c2_structure
    iid, state = a; f = ESBD/f'{iid}_{state}.json'
    if f.exists(): return
    if state == 'rel':
        d = json.loads((REL/f'{iid}.json').read_text())
        if 'structure' not in d: f.write_text(json.dumps({'error': d.get('error')})); return
        s = Structure.from_dict(d['structure'])
    else: s = Structure.from_dict(json.loads((UNR/f'{iid}.json').read_text()))
    R = Rotation.random(NROT, random_state=SEED_ROT).as_matrix(); vals = []
    for k, Rk in enumerate([np.eye(3)] + list(R)):
        v = Structure(Lattice(s.lattice.matrix @ Rk.T), s.species, s.frac_coords) if k else s
        vals.append(c2_structure(v, 'Li', D7.CUT)['C2_3D'])
    f.write_text(json.dumps({'id': iid, 'state': state, 'esb': vals}, default=float))


def esb(w):
    from multiprocessing import Pool
    ESBD.mkdir(parents=True, exist_ok=True); items = json.loads((OUT/'items.json').read_text())
    J = [(it['id'], st) for it in items for st in ('unr', 'rel') if st == 'unr' or (REL/f"{it['id']}.json").exists()]
    with Pool(w, maxtasksperchild=10) as p: list(p.imap_unordered(_esb_job, J))


def gate():
    items = json.loads((OUT/'items.json').read_text()); E = {}
    for p in ESBD.glob('*.json'):
        d = json.loads(p.read_text())
        if 'esb' in d: E[(d['id'], d['state'])] = np.array([x if x is not None and np.isfinite(x) else np.inf for x in d['esb']], float)
    v11 = lambda k: (float(E[k].mean()) if k in E and np.all(np.isfinite(E[k])) else None)
    sd_rel = [float(E[(it['id'], 'rel')].std(ddof=1)) for it in items if (it['id'], 'rel') in E and np.all(np.isfinite(E[(it['id'], 'rel')]))]
    sig = float(np.median(sd_rel))/np.sqrt(5) if sd_rel else None; out = {'sigma_res (v1.1 residual orientation noise)': sig, 'n structures with 5 finite orientations (relaxed)': len(sd_rel)}
    nonfin = [k for k in E if not np.all(np.isfinite(E[k]))]; out['non-percolating (id, state)'] = nonfin
    for st in ('rel', 'unr'):
        dd = []
        for it in items:
            if it['kind'] != 'dope_target': continue
            a, b = v11((it['id'], st)), v11((it['parent'], st))
            if a is not None and b is not None: dd.append(abs(a - b))
        out[f'S_dope_{st} (median |dESB|, n)'] = (float(np.median(dd)) if dd else None, len(dd))
        ss = []
        for mid in sorted({it['mid'] for it in items if it['kind'] == 'disorder'}):
            v = [v11((f'x{mid}_{k}', st)) for k in range(4)]; v = [x for x in v if x is not None]
            if len(v) >= 3: ss.append(float(np.std(v, ddof=1)))
        out[f'S_dis_{st} (median SD over configs, n)'] = (float(np.median(ss)) if ss else None, len(ss))
    sd, su = out['S_dope_rel (median |dESB|, n)'][0], out['S_dope_unr (median |dESB|, n)'][0]
    xd, xu = out['S_dis_rel (median SD over configs, n)'][0], out['S_dis_unr (median SD over configs, n)'][0]
    out['GATE dope (>=3 sigma and >=2x unrelaxed)'] = bool(sd is not None and sig and sd >= 3*sig and sd >= 2*su)
    out['GATE disorder (>=3 sigma and >=2x unrelaxed)'] = bool(xd is not None and sig and xd >= 3*sig and xd >= 2*xu)
    R = [json.loads(p.read_text()) for p in REL.glob('*.json')]
    out['relax: n, n converged, n errors'] = [len(R), sum(bool(r.get('converged')) for r in R), sum('error' in r for r in R)]
    out['relax: volume ratio median [min, max]'] = [float(np.median([r['vol_ratio'] for r in R if 'vol_ratio' in r])), float(min(r['vol_ratio'] for r in R if 'vol_ratio' in r)), float(max(r['vol_ratio'] for r in R if 'vol_ratio' in r))]
    out['relax: median |ESB_v1.1 rel - unr|'] = float(np.median([abs(v11((it['id'], 'rel')) - v11((it['id'], 'unr'))) for it in items if v11((it['id'], 'rel')) is not None and v11((it['id'], 'unr')) is not None]))
    out['per item v1.1 (unr, rel)'] = {it['id']: (v11((it['id'], 'unr')), v11((it['id'], 'rel'))) for it in items}
    (OUT/'gate.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps({k: v for k, v in out.items() if k != 'per item v1.1 (unr, rel)'}, indent=1, default=float))


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'prep': prep()
    elif m == 'relax': relax()
    elif m == 'esb': esb(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif m == 'gate': gate()
