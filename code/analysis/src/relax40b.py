"""Round 40b: relaxation-path noise (pre-registered: experiments/relax40/protocol.md, section 40b).
  experiments/dd_venv/bin/python -I -W ignore src/relax40b.py prep
  MD_THREADS=2 experiments/sim_venv/bin/python -I -W ignore src/relax40b.py relax
  experiments/dd_venv/bin/python -I -W ignore src/relax40b.py esb [workers]
  experiments/dd_venv/bin/python -I -W ignore src/relax40b.py gate
No conductivity label is read anywhere in this file.
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R40 = ROOT/'experiments/relax40'; OUT = R40/'repeat'
UNR, REL, ESBD = OUT/'unrelaxed', OUT/'relaxed', OUT/'esb'
BASES = ['d5_p', 'd10_p', 'd12_p', 'd138_p', 'xusm-16_0', 'xusm-27_0', 'xusm-71_0', 'xusm-81_0']
SIG, SEED0, NROT, SEED_ROT = 0.02, 65400, 4, 65101
S_DOPE, S_DIS = 0.008642563904448066, 0.003438176331523048          # round-40 gate values (gate.json)


def prep():
    from pymatgen.core import Structure
    UNR.mkdir(parents=True, exist_ok=True); items = []
    for b, bid in enumerate(BASES):
        s = Structure.from_dict(json.loads((R40/'unrelaxed'/f'{bid}.json').read_text()))
        for j in (1, 2):
            rng = np.random.default_rng(SEED0 + 10*b + j); v = s.copy()
            cart = s.cart_coords + rng.normal(0, SIG, s.cart_coords.shape)
            v = Structure(s.lattice, s.species, cart, coords_are_cartesian=True)
            iid = f'{bid}_r{j}'; (UNR/f'{iid}.json').write_text(json.dumps(v.as_dict())); items.append({'id': iid, 'base': bid, 'j': j, 'n_atoms': len(v)})
    (OUT/'items.json').write_text(json.dumps(items, indent=1)); print(len(items), 'rattled structures')


def relax():
    import relax40 as R
    R.OUT, R.UNR, R.REL = OUT, UNR, REL; R.relax()


def _job(a):                                   # spawn start method: re-point relax40's globals inside each worker
    import relax40 as R
    R.OUT, R.UNR, R.REL, R.ESBD = OUT, UNR, REL, ESBD; R._esb_job(a)


def esb(w):
    from multiprocessing import Pool
    ESBD.mkdir(parents=True, exist_ok=True); items = json.loads((OUT/'items.json').read_text())
    J = [(it['id'], 'rel') for it in items if (REL/f"{it['id']}.json").exists()]
    with Pool(w, maxtasksperchild=10) as p: list(p.imap_unordered(_job, J))


def gate():
    v11 = lambda f: (lambda a: float(a.mean()) if np.all(np.isfinite(a)) else None)(np.array([x if x is not None else np.inf for x in json.loads(f.read_text())['esb']], float)) if f.exists() else None
    items40 = {it['id']: it for it in json.loads((R40/'items.json').read_text())}
    E = {b: [v11(R40/'esb'/f'{b}_rel.json')] + [v11(ESBD/f'{b}_r{j}_rel.json') for j in (1, 2)] for b in BASES}
    out = {'ESB_v1.1 (orig, r1, r2)': E}; sd = {b: float(np.std(v, ddof=1)) for b, v in E.items() if all(x is not None for x in v)}
    med = lambda ks: float(np.median([sd[k] for k in ks if k in sd])) if any(k in sd for k in ks) else None
    sp, sa, sx = med(BASES), med(BASES[:4]), med(BASES[4:])
    out.update({'sigma_relax per base': sd, 'sigma_pool': sp, 'sigma_par': sa, 'sigma_dis': sx, 'n bases complete': len(sd)})
    alt, raw = [], []
    for iid, it in items40.items():
        if it['kind'] != 'dope_target': continue
        t = v11(R40/'esb'/f'{iid}_rel.json'); pv = E[it['parent']]
        if t is None or any(x is None for x in pv): continue
        alt.append(abs(t - float(np.mean(pv)))); raw.append(abs(t - pv[0]))
    salt = float(np.median(alt)) if alt else None; k2 = 3*np.sqrt(2)
    out['S_dope (round 40)'], out['S_dope_alt'], out['S_dis (round 40)'] = S_DOPE, salt, S_DIS
    out['dope thresholds 3*sqrt2*sigma (pool, par)'] = [k2*sp if sp else None, k2*sa if sa else None]
    out['dis thresholds 3*sigma (pool, dis)'] = [3*sp if sp else None, 3*sx if sx else None]
    out['GATE dope'] = bool(sp is not None and sa is not None and salt is not None and S_DOPE >= k2*sp and S_DOPE >= k2*sa and salt >= k2*sp)
    out['GATE disorder'] = bool(sp is not None and sx is not None and S_DIS >= 3*sp and S_DIS >= 3*sx)
    out['report: fraction of dope pairs |d| > 3*sqrt2*sigma_pool'] = float(np.mean(np.array(raw) > k2*sp)) if raw and sp else None
    out['report: mean shift rattled - orig'] = {b: float(np.mean(v[1:]) - v[0]) for b, v in E.items() if all(x is not None for x in v)}
    rr = {p.stem: json.loads(p.read_text()) for p in REL.glob('*.json')}
    out['report: relax (id: steps, converged, fmax, vol_ratio)'] = {k: [r.get('steps'), r.get('converged'), r.get('fmax_last'), r.get('vol_ratio')] if 'error' not in r else r['error'] for k, r in sorted(rr.items())}
    (OUT/'gate.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'prep': prep()
    elif m == 'relax': relax()
    elif m == 'esb': esb(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif m == 'gate': gate()
