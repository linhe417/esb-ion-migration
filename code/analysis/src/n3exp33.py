"""Round 33: ESB + N3 (bond-valence coordination deficit, nu = 0.3 frozen in round 26) on experimental-sigma sets.
  experiments/dd_venv/bin/python -I -W ignore src/n3exp33.py compute [workers]
  experiments/dd_venv/bin/python -I -W ignore src/n3exp33.py evaluate
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.special import erfc
from ase.io import read
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
import c2_fast as CF
import s4_struct_run as S4

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/discover33/n3'
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}; NU, B_BV, SEED = 0.3, 0.37, 63700


def c2_path_n3(cart, elem, q, cation, x0, x1, q_m, cutoff, lam=CF.LAM, rho=CF.RHO, return_ec=False):
    H = x1 - x0; L = float(np.linalg.norm(H)); u = H/L; mid = 0.5*(x0 + x1)
    keep = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + CF.RADII[-1] + CF.LOCAL
    c, el, qq, cat = cart[keep], elem[keep], q[keep], cation[keep]
    d0 = np.linalg.norm(c - x0, axis=1); d1 = np.linalg.norm(c - x1, axis=1); rref = np.full(len(c), np.nan)
    for e in set(el):
        co = cutoff.get(e)
        if co is None or not np.isfinite(co): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= co], d1[m][d1[m] <= co]])
        if len(v): rref[m] = v.mean()
    ok = np.isfinite(rref); an = ok & np.array([x in ANIONS for x in el])
    off = CF._offsets(u); sl = np.arange(1, CF.NSLICE + 1)/(CF.NSLICE + 1)
    pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
    D = np.maximum(np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=-1), 1e-3)
    Ec = q_m*(qq[cat][None, :]*erfc(D[:, cat]/rho)/D[:, cat]).sum(1)
    Es = (np.clip(rref[ok][None, :] - D[:, ok], 0, None)**2).sum(1)
    N = np.exp((rref[an][None, :] - D[:, an])/B_BV).sum(1); N0 = 0.5*(N[0] + N[1])
    U = np.clip(1 - N/N0, 0, None)**2 if N0 > 0 else np.zeros_like(N)
    out = []
    for E in ([Ec + lam*Es + NU*U, Ec] if return_ec else [Ec + lam*Es + NU*U]):
        g = E[2:].reshape(CF.NSLICE, len(off)); out.append(float(g.min(1).max() - (E[0] + E[1])/2))
    return (out[0], out[1], L) if return_ec else (out[0], L)


S4.c2_path = c2_path_n3      # c2_structure looks c2_path up in its own module namespace


def load(key):
    kind, name = key.split(':', 1)
    if kind == 'bvel': return Structure.from_file(str(ROOT/'experiments/screen21/cif'/f'{name}.cif'))
    return AseAtomsAdaptor.get_structure(read(str(ROOT/'data/processed/physical_integer_v1/structures'/f'{name}_s42.extxyz')))


def job(key):
    out = OUT/f"{key.replace(':', '__')}.json"
    if out.exists(): return
    t = time.time(); rec = {'key': key}
    try:
        r = S4.c2_structure(load(key), 'Li', CUT); rec.update({'ESBN3_3D': r['C2_3D'], 'Ec_3D': r['Ec_3D'], 'hop_3D': r['hop_3D']})
    except Exception as ex: rec['error'] = repr(ex)
    rec['seconds'] = time.time() - t; tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


def keys():
    V = pd.read_csv(ROOT/'experiments/discover33/static_validation.csv')
    bvel = sorted({m for s in V.mids for m in s.split(',')})
    st = pd.read_csv(ROOT/'data/processed/physical_integer_v1/summary/repair_status.csv', dtype={'name': str})
    usm = st[st.status.isin(['unchanged', 'repaired'])].name.tolist()
    return [f'bvel:{m}' for m in bvel] + [f'usm:{n}' for n in usm]


def compute(w):
    OUT.mkdir(parents=True, exist_ok=True); k = keys(); print('jobs', len(k), flush=True)
    with Pool(w) as p:
        for i, _ in enumerate(p.imap_unordered(job, k), 1):
            if i % 25 == 0: print(i, time.strftime('%H:%M:%S'), flush=True)


sp = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def boot(fn, grp, B=2000):
    rng = np.random.default_rng(SEED); g = pd.Series(grp).astype(str); u = g.unique(); idx = {k: np.where(g.values == k)[0] for k in u}; v = []
    for _ in range(B):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); v.append(fn(i))
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def fill(v): v = np.asarray(v, float); return np.where(np.isfinite(v), v, np.nanmax(v) + 1)


def block(y, esb, n3, grp, bvse=None, halide=None):
    from sklearn.metrics import roc_auc_score
    fast = (y >= -4).astype(int); e, n = -fill(esb), -fill(n3); a = np.arange(len(y))
    f = lambda i: sp(n[i], y[i]) - sp(e[i], y[i])
    r = {'n': len(y), 'n_fast': int(fast.sum()), 'rho -ESB': sp(e, y), 'rho -ESB+N3': sp(n, y), 'delta': f(a), 'delta 95%': boot(f, grp),
         'AUC -ESB': roc_auc_score(fast, e), 'AUC -ESB+N3': roc_auc_score(fast, n)}
    if bvse is not None:
        b = -fill(bvse); g = lambda i: sp(n[i], y[i]) - sp(b[i], y[i])
        r.update({'rho -BVSE': sp(b, y), 'AUC -BVSE': roc_auc_score(fast, b), 'ESB+N3 minus BVSE': g(a), 'ESB+N3 minus BVSE 95%': boot(g, grp),
                  'ESB minus BVSE': sp(e, y) - sp(b, y)})
    if halide is not None and halide.sum() >= 8:
        h = np.where(halide)[0]
        r['halide'] = {'n': len(h), 'n_fast': int(fast[h].sum()), 'rho -ESB': sp(e[h], y[h]), 'rho -ESB+N3': sp(n[h], y[h]),
                       'delta 95%': boot(lambda i: sp(n[h][i], y[h][i]) - sp(e[h][i], y[h][i]), grp[h])}
        if bvse is not None: r['halide']['rho -BVSE'] = sp(-fill(bvse)[h], y[h])
    return r


def evaluate():
    R = pd.DataFrame([json.loads(p.read_text()) for p in OUT.glob('*.json')]); R = R.set_index('key')
    V = pd.read_csv(ROOT/'experiments/discover33/static_validation.csv')
    V['ESBN3'] = [np.nanmedian([R.ESBN3_3D.get(f'bvel:{m}', np.nan) for m in s.split(',')]) if any(np.isfinite(R.ESBN3_3D.get(f'bvel:{m}', np.nan)) for m in s.split(',')) else np.nan for s in V.mids]
    a = block(V.logsig.to_numpy(), V.ESB_3D.to_numpy(), V.ESBN3.to_numpy(), V.red.to_numpy(), V.BVSE_E3D.to_numpy(), (V.chem == 'halide').to_numpy())
    U = pd.read_csv(ROOT/'experiments/discover33/usm_validation.csv', dtype={'name': str})
    U['ESBN3'] = [R.ESBN3_3D.get(f'usm:{n}', np.nan) for n in U.name]
    b = block(U.log_target.to_numpy(), U.C2_3D.to_numpy(), U.ESBN3.to_numpy(), U.leakage_group_id.astype(str).to_numpy(), None,
              (U.chemistry_class == 'halide (no O/S)').to_numpy())
    out = {'(a) 118 formulas (BVEL13k structures)': a, '(b) USMNet 163': b, 'errors': int(R.get('error', pd.Series(dtype=object)).notna().sum())}
    out['useful (both delta lo > 0)'] = bool(a['delta 95%'][0] > 0 and b['delta 95%'][0] > 0)
    (ROOT/'experiments/discover33/n3_summary.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'compute': lambda: compute(int(sys.argv[2]) if len(sys.argv) > 2 else 2), 'evaluate': evaluate}[sys.argv[1]]()
