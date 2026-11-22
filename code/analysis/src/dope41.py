"""Round 41 (stage 1, plan A): relaxed virtual doping structures vs within-series conductivity order
(pre-registered: experiments/dope41/protocol.md).
  experiments/dd_venv/bin/python -I -W ignore src/dope41.py prep        # build structures, reuse identical round-40 relaxations
  MD_THREADS=2 experiments/sim_venv/bin/python -I -W ignore src/dope41.py relax
  experiments/dd_venv/bin/python -I -W ignore src/dope41.py esb [workers]
  experiments/dd_venv/bin/python -I -W ignore src/dope41.py report     # the only step that reads labels
"""
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/dope41'; R40 = ROOT/'experiments/relax40'
UNR, REL, ESBD = OUT/'unrelaxed', OUT/'relaxed', OUT/'esb'
SERIES = [5, 10, 12, 15, 17, 20, 64, 138]; SEED_V = 65000; SEED_PERM = 65010; NPERM = 10000


def _comps():
    return {int(k): v for k, v in json.loads((ROOT/'experiments/dope37/comps.json').read_text()).items()}


def _same(a, b):
    return (len(a) == len(b) and [x.symbol for x in a.species] == [x.symbol for x in b.species]
            and np.allclose(a.lattice.matrix, b.lattice.matrix, atol=1e-6) and np.allclose(a.cart_coords, b.cart_coords, atol=1e-6))


def prep():
    from pymatgen.core import Structure
    import dope37 as D7
    for d in (UNR, REL, ESBD): d.mkdir(parents=True, exist_ok=True)
    C = _comps(); items, dropped, reused = [], [], []
    for g in SERIES:
        p = D7.parents(g, C[g])[0]; P = C[g][p]
        for t in range(len(C[g])):
            iid = f'{g}_{p}_{t}'
            if t == p: s = D7.load(P['rep_name'])
            else:
                s, info = D7.build(P['rep'], P['rep_name'], C[g][t]['composition'], SEED_V)
                if s is None: dropped.append({'g': g, 'p': p, 't': t, 'composition': C[g][t]['composition'], 'info': info}); continue
            (UNR/f'{iid}.json').write_text(json.dumps(s.as_dict()))
            items.append({'id': iid, 'g': g, 'p': p, 't': t, 'parent': f'{g}_{p}_{p}', 'n_atoms': len(s)})
            cand = (f'd{g}_p' if t == p else f'd{g}_t{t}') if (g in (5, 10, 12, 138) and p == 0) else ('xusm-27_0' if (g == 20 and t == p) else None)
            if cand and (R40/'relaxed'/f'{cand}.json').exists():
                old = Structure.from_dict(json.loads((R40/'unrelaxed'/f'{cand}.json').read_text()))
                if _same(s, old):
                    shutil.copy(R40/'relaxed'/f'{cand}.json', REL/f'{iid}.json')
                    for st in ('unr', 'rel'):
                        d = json.loads((R40/'esb'/f'{cand}_{st}.json').read_text()); d['id'] = iid; d['reused_from'] = cand
                        (ESBD/f'{iid}_{st}.json').write_text(json.dumps(d))
                    reused.append((iid, cand))
                else: print('NOT identical, will relax again:', iid, cand)
    (OUT/'items.json').write_text(json.dumps(items, indent=1)); (OUT/'dropped.json').write_text(json.dumps(dropped, indent=1, default=str))
    (OUT/'reused.json').write_text(json.dumps(reused, indent=1))
    print(len(items), 'structures;', len(dropped), 'not representable;', len(reused), 'reused from round 40;', len(items) - len(reused), 'to relax')


def relax():
    import relax40 as R
    R.OUT, R.UNR, R.REL = OUT, UNR, REL; R.relax()


def _job(a):                                   # spawn start method: re-point relax40's globals inside each worker
    import relax40 as R
    R.OUT, R.UNR, R.REL, R.ESBD = OUT, UNR, REL, ESBD; R._esb_job(a)


def esb(w):
    from multiprocessing import Pool
    items = json.loads((OUT/'items.json').read_text())
    J = [(it['id'], st) for it in items for st in ('unr', 'rel') if st == 'unr' or (REL/f"{it['id']}.json").exists()]
    with Pool(w, maxtasksperchild=10) as p: list(p.imap_unordered(_job, J))


def report():
    import pandas as pd
    from pymatgen.core import Structure, Composition
    from s4_struct_run import ANIONS
    from dope37 import srho
    C = _comps(); items = json.loads((OUT/'items.json').read_text())

    def esbv(iid, st, k=None):
        f = ESBD/f'{iid}_{st}.json'
        if not f.exists(): return np.nan
        d = json.loads(f.read_text())
        if 'esb' not in d: return np.nan
        a = np.array([x if x is not None and np.isfinite(x) else np.inf for x in d['esb']], float)
        return float(a[0]) if k == 0 else (float(a.mean()) if np.all(np.isfinite(a)) else np.inf)
    vpa = lambda s: s.volume/sum(1 for x in s if x.specie.symbol in ANIONS)
    rows = []
    for it in items:
        g, t = it['g'], it['t']; r = json.loads((REL/f"{it['id']}.json").read_text()) if (REL/f"{it['id']}.json").exists() else {}
        su = Structure.from_dict(json.loads((UNR/f"{it['id']}.json").read_text())); sr = Structure.from_dict(r['structure']) if 'structure' in r else None
        c = Composition(C[g][t]['composition'])
        rows.append({**it, 'comp': C[g][t]['composition'], 'y': C[g][t]['y'], 'E_rel': esbv(it['id'], 'rel'), 'E_unr': esbv(it['id'], 'unr'),
                     'E_rel_v10': esbv(it['id'], 'rel', 0), 'vol_rel': vpa(sr) if sr is not None else np.nan, 'vol_unr': vpa(su),
                     'ESB_real': C[g][t]['ESB_real'] if C[g][t]['ESB_real'] is not None else np.nan,
                     'lipa': c['Li']/sum(v for e, v in c.items() if e.symbol in ANIONS),
                     'converged': r.get('converged'), 'vol_ratio': r.get('vol_ratio'), 'relax_error': r.get('error')})
    A = pd.DataFrame(rows); A.to_csv(OUT/'table.csv', index=False)

    def M(col, sign, series=SERIES, yperm=None):
        per = {}
        for g in series:
            d = A[(A.g == g) & A[col].notna()]
            y = d.y.to_numpy() if yperm is None else np.array([yperm[g][t] for t in d.t])
            per[g] = srho(sign*d[col].to_numpy(), y) if len(d) >= 3 else 0.0
        return float(np.mean(list(per.values()))), per
    out = {'n structures': len(A), 'n relaxed': int(A.vol_rel.notna().sum()), 'n relax errors': int(A.relax_error.notna().sum()),
           'n not converged': int((A.converged == False).sum()), 'not representable': json.loads((OUT/'dropped.json').read_text())}
    for name, col, sign in [('ESB_v1.1 relaxed', 'E_rel', -1), ('vol_per_anion relaxed', 'vol_rel', +1), ('ESB_v1.1 unrelaxed', 'E_unr', -1),
                            ('vol_per_anion unrelaxed', 'vol_unr', +1), ('ESB_v1.0 relaxed', 'E_rel_v10', -1), ('ESB_real (real structures)', 'ESB_real', -1),
                            ('Li_per_anion', 'lipa', +1)]:
        m, per = M(col, sign); m7, _ = M(col, sign, [g for g in SERIES if g != 20])
        out[name] = {'M': m, 'per series': per, 'n series >0': int(sum(v > 0 for v in per.values())), 'M without series 20': m7}
    rng = np.random.default_rng(SEED_PERM); null = []
    for _ in range(NPERM):
        yp = {g: dict(zip(range(len(C[g])), rng.permutation([c['y'] for c in C[g]]))) for g in SERIES}; null.append(M('E_rel', -1, yperm=yp)[0])
    E = out['ESB_v1.1 relaxed']; E['perm p'] = float(np.mean(np.array(null) >= E['M']))
    c = {'1 M>=0.30': E['M'] >= 0.30, '2 >=6/8 series >0': E['n series >0'] >= 6, '3 perm p<0.05': E['perm p'] < 0.05,
         '4 M(ESB)-M(vol relaxed)>=0.10': E['M'] - out['vol_per_anion relaxed']['M'] >= 0.10}
    out['criteria'] = c; out['USEFUL'] = bool(all(c.values()))
    acc = {}
    for g in SERIES:
        d = A[A.g == g]; base = d[d.t == d.p]
        if not len(base) or not np.isfinite(base.E_rel.iloc[0]): acc[g] = (None, 0); continue
        v = []
        for r in d[d.t != d.p].itertuples():
            dE, dy = r.E_rel - base.E_rel.iloc[0], r.y - base.y.iloc[0]
            if dy != 0 and np.isfinite(r.E_rel): v.append(0.5 if dE == 0 else float(np.sign(-dE) == np.sign(dy)))
        acc[g] = (float(np.mean(v)), len(v)) if v else (None, 0)
    out['secondary: direction accuracy per series (acc, n)'] = acc
    out['secondary: series mean direction accuracy'] = float(np.mean([a for a, n in acc.values() if a is not None]))
    out['secondary: unconverged fraction'] = float((A.converged == False).mean())
    out['secondary: volume ratio median [min, max], series 20 median'] = [float(A.vol_ratio.median()), float(A.vol_ratio.min()), float(A.vol_ratio.max()), float(A[A.g == 20].vol_ratio.median())]
    (OUT/'results.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps({k: v for k, v in out.items() if k != 'not representable'}, indent=1, default=float))
    print(A.sort_values(['g', 'y'])[['g', 't', 'comp', 'y', 'E_rel', 'E_unr', 'vol_rel', 'ESB_real', 'converged', 'vol_ratio']].round(4).to_string(index=False))


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'prep': prep()
    elif m == 'relax': relax()
    elif m == 'esb': esb(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif m == 'report': report()
