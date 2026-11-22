"""Round 34, third test (pre-registered in experiments/qeq34/protocol.md, "第三项：路径几何"): finer / wider ESB search grid.
  experiments/feature_venv/bin/python -W ignore -m src.pathgeo34 features [nproc]
  experiments/feature_venv/bin/python -W ignore -m src.pathgeo34 analyse
Same geometry builders and charges as src/esbqeq34 (formal charges, original rref); only the perpendicular offsets change.
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc

from .c2_fast import NSLICE
from . import components25 as C25
from . import novel26 as N26
from . import novel30 as N30
from . import esbqeq34 as Q34

OUT = Q34.OUT
GRIDS = {'I1': (np.arange(0.15, 1.501, 0.15), 8), 'G-ang': (np.arange(0.15, 1.501, 0.15), 24), 'G-full': (np.arange(0.15, 1.951, 0.15), 24)}
SEED3, B = 64300, 2000


def offsets(u, radii, nang):
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1); t = np.deg2rad(np.arange(nang)*360/nang)
    return np.vstack([np.zeros(3)] + [r*(np.cos(x)*e1 + np.sin(x)*e2) for r in radii for x in t])


def energies(cI, cF, rref, q, cat, qm, x0, x1, off):
    H = x1 - x0; sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); ok = np.isfinite(rref)
    def E(P, fr):
        D = np.maximum(np.linalg.norm(P[:, None] - fr[None], axis=-1), 1e-3)
        return qm*(q[cat][None]*erfc(D[:, cat]/1.5)/D[:, cat]).sum(1) + 0.1*(np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
    e0 = E(x0[None], cI)[0]; e1 = E(x1[None], cF)[0]
    smin = [E(x0 + s*H + off, cI + s*(cF - cI)).min() for s in sl]
    return float(max(smin) - 0.5*(e0 + e1))


def job(a):
    kind, key, args = a
    try:
        cI, cF, el, qf, cat, qmf, x0, x1, rI, rsh, diffs, miss = Q34.shannon_refs(kind, args)
        u = (x1 - x0)/np.linalg.norm(x1 - x0); out = {}
        for g, (radii, nang) in GRIDS.items():
            off = offsets(u, radii, nang); out[g] = energies(cI, cF, rI, qf, cat, qmf, x0, x1, off)
            if g == 'G-full': out['G-full+Shannon'] = energies(cI, cF, rsh, qf, cat, qmf, x0, x1, off)
        return key, out
    except Exception as ex:
        return key, repr(ex)


def features(nproc=2):
    for name, args in Q34.jobs().items():
        f = OUT/f'pathgeo_{name}.json'
        if f.exists(): continue
        with Pool(nproc) as p: res = p.map(job, args, chunksize=4)
        ok = {k: v for k, v in res if isinstance(v, dict)}; bad = [(k, v) for k, v in res if not isinstance(v, dict)]
        f.write_text(json.dumps(ok)); print(name, 'ok', len(ok), 'errors', len(bad), bad[:5], flush=True)


def analyse():
    S = C25.load_sets(); N30.attach(S); rng = np.random.default_rng(SEED3); V = ['I1', 'G-ang', 'G-full', 'G-full+Shannon']
    for nm, f in Q34.SETS.items():
        d = json.loads((OUT/f'pathgeo_{f}.json').read_text()); t = S[nm]['t']
        ids = (t.icsd + '|' + t.path.astype(str) + '|' + t.ion) if f == 'uma' else (t.edge_id if f == 'litraj' else t.jid.astype(str))
        for v in V: S[nm][v] = np.array([d.get(str(i), {}).get(v, np.nan) for i in ids], float)
        S[nm]['I1_stored'] = N26.minimax(S[nm]['EI1'])
        S[nm]['missing_pg'] = int(np.isnan(S[nm]['I1']).sum())
    sub = {'soft (sulfide+halide)': lambda ch: np.isin(ch, ['sulfide', 'halide']), 'halide': lambda ch: ch == 'halide',
           'sulfide': lambda ch: ch == 'sulfide', 'all': lambda ch: np.ones(len(ch), bool), 'oxide': lambda ch: ch == 'oxide'}
    P = {}
    for nm in Q34.SETS:
        s = S[nm]; ch = s['t'].chem.to_numpy(); fin = np.isfinite(s['y']) & np.all([np.isfinite(s[v]) for v in V], axis=0)
        P[nm] = {k: np.where(fin & f(ch))[0] for k, f in sub.items()}
    out = {'missing': {nm: S[nm]['missing_pg'] for nm in Q34.SETS},
           'consistency max |I1 recomputed - stored|': {nm: float(np.nanmax(np.abs(S[nm]['I1'] - S[nm]['I1_stored']))) for nm in Q34.SETS},
           'per_set': {}}
    for nm in Q34.SETS:
        s = S[nm]; o = {}
        for k, idx in P[nm].items():
            o[k] = {'n': len(idx), **{v: C25.pooled(s[v], s['y'], s['ion'], idx) for v in V}}
            if nm == 'LiTraj': o[k]['BVSE'] = C25.pooled(s['t'].em_bvse.to_numpy(float), s['y'], s['ion'], idx)
        out['per_set'][nm] = o
    def wmean(a, b, k, boot):
        tot, w = 0.0, 0
        for nm in Q34.SETS:
            s = S[nm]; idx = P[nm][k]
            if len(idx) < 3: continue
            if boot:
                g = s['grp'][idx]; u = np.unique(g); pos = {x: idx[g == x] for x in u}; idx = np.concatenate([pos[x] for x in rng.choice(u, len(u))])
            d = C25.pooled(s[a], s['y'], s['ion'], idx) - C25.pooled(s[b], s['y'], s['ion'], idx)
            if not np.isfinite(d): continue
            tot += d*len(P[nm][k]); w += len(P[nm][k])
        return tot/w if w else np.nan
    for k in sub:
        for a, b in [('G-full', 'I1'), ('G-ang', 'I1')]:
            bs = [wmean(a, b, k, True) for _ in range(B)]
            out[f'weighted {k}: {a} - {b}'] = [wmean(a, b, k, False), list(np.nanpercentile(bs, [2.5, 97.5]))]
    out['PRIMARY passed (soft G-full - I1 lo > 0)'] = bool(out['weighted soft (sulfide+halide): G-full - I1'][1][0] > 0)
    (OUT/'summary_pathgeo.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'features': features(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif sys.argv[1] == 'analyse': analyse()
