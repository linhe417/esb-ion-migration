"""Round 20 (pre-registered: experiments/litraj20/protocol.md): ESB v1.0 on the independent LiTraj nebDFT2k set.
Run: experiments/feature_venv/bin/python -W ignore -m src.litraj20
"""
import csv
import io
import json
import math
import zipfile
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score

from .common import ROOT
from .c2_fast import _offsets, NSLICE, RHO, LAM
from .litraj_io import read_frames, mover

OUT = ROOT/'experiments/litraj20'
ZIP = ROOT/'data/external/litraj/nebDFT2k.zip'
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
OXI = json.loads((OUT/'oxidation.json').read_text())
NB = 5000
SEED = 61160
LOW = 0.5


def cloud(lat, pos, reach):
    sp = [abs(np.linalg.det(lat))/np.linalg.norm(np.cross(lat[(a+1) % 3], lat[(a+2) % 3])) for a in range(3)]
    n = [int(math.ceil(reach/x)) + 1 for x in sp]
    sh = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)])
    return (pos[None, :, :] + (sh @ lat)[:, None, :]).reshape(-1, 3), len(sh)


def job(edge):
    try:
        z = zipfile.ZipFile(ZIP)
        init = read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode())
        rel = read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
        lat, sp, p0, _ = init[0]; k, x0, x1 = mover(init)
        H = x1 - x0; L = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1)
        # DFT-NEB transition-state position of the mover (same atom order as init; checked by displacement)
        E = np.array([f[3] for f in rel]); t = int(np.argmax(E)); inv = np.linalg.inv(rel[t][0])
        dts = (rel[t][2][k] - x0) @ inv; dts -= np.round(dts); xts = x0 + dts @ rel[t][0]
        keep = np.arange(len(sp)) != k
        cart, nimg = cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); el = np.tile(sp[keep], nimg)
        near = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = OXI[edge]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANIONS for e in el])
        d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1)
        rref = np.full(len(el), np.nan); ref = {}
        for e in set(el):
            c = CUT.get(e)
            if c is None or not np.isfinite(c): continue
            m = el == e; v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
            if len(v): rref[m] = v.mean(); ref[e] = v.mean()
        off = _offsets(H/L); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1); no = len(off)
        pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
        D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3)
        ok = np.isfinite(rref); Es = (np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
        Ec = 1.0*(q[cat][None]*erfc(D[:, cat]/RHO)/D[:, cat]).sum(1)

        def esb(Ev):
            g = Ev[2:].reshape(NSLICE, no); return float(g.min(1).max() - (Ev[0] + Ev[1])/2), g
        Ef = Ec + LAM*Es
        v_full, g = esb(Ef); si = int(np.argmax(g.min(1))); p_esb = pts[2 + si*no + int(np.argmin(g[si]))]

        def dd_at(p):
            dp = np.linalg.norm(cart - p, axis=1)
            vals = [ref[e] - dp[el == e].min() for e in ref]
            return float(max(vals)) if vals else np.nan
        return {'edge_id': edge, 'hop_A': L, 'ESB': v_full, 'ESB_steric_only': esb(Es)[0], 'ESB_elec_only': esb(Ec)[0],
                'dd_at_ESB_TS': dd_at(p_esb), 'dd_NEB': dd_at(xts), 'ts_image': t, 'n_images': len(rel),
                'esb_ts_error_A': float(np.linalg.norm(p_esb - xts))}
    except Exception as ex:
        return {'edge_id': edge, 'error': repr(ex)}


def auc(low, s): return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))
def rq(x): return rankdata(x)/len(x)


def chem(cs):
    e = set(cs.split('-'))
    if 'O' in e and e & {'S', 'Se', 'Te'}: return 'mixed'
    if 'O' in e: return 'oxide'
    if e & {'S', 'Se', 'Te'}: return 'sulfide'
    if e & {'F', 'Cl', 'Br', 'I'}: return 'halide'
    if 'N' in e: return 'nitride'
    return 'other'


def main():
    z = zipfile.ZipFile(ZIP)
    idx = pd.DataFrame(list(csv.DictReader(io.StringIO(z.read('nebDFT2k/nebDFT2k_index.csv').decode()))))
    for c in ['em_bvse', 'em_dft']: idx[c] = pd.to_numeric(idx[c], errors='coerce')
    cache = OUT/'features.csv'
    if cache.exists(): F = pd.read_csv(cache)
    else:
        with Pool(5) as p: F = pd.DataFrame(p.map(job, idx.edge_id.tolist(), chunksize=8))
        F.to_csv(cache, index=False)
    d = idx.merge(F, on='edge_id')
    summ = {'hops': len(d), 'errors': int(d.get('error', pd.Series(dtype=object)).notna().sum()) if 'error' in d else 0}
    if 'error' in d: d = d[d.error.isna()].copy()
    d = d.dropna(subset=['em_dft', 'ESB', 'dd_NEB', 'em_bvse', 'dd_at_ESB_TS']).reset_index(drop=True)
    d['combo'] = 0.5*(rq(d.ESB) + rq(d.dd_at_ESB_TS)); d['chem'] = d.chemsys.map(chem)
    summ.update(n=len(d), materials=int(d.material_id.nunique()), low_frac=float((d.em_dft < LOW).mean()),
                ts_image_at_endpoint=int(((d.ts_image == 0) | (d.ts_image == d.n_images - 1)).sum()),
                esb_ts_error_median_A=float(d.esb_ts_error_A.median()))
    d.to_csv(OUT/'analysis_table.csv', index=False)
    y = d.em_dft.to_numpy(); low = (y < LOW).astype(int)
    desc = {'combo (NEB-free)': d.combo, 'ESB (NEB-free)': d.ESB, 'Δd@ESB-TS (NEB-free)': d.dd_at_ESB_TS, 'Δd at DFT-NEB TS': d.dd_NEB,
            'BVSE-NEB barrier': d.em_bvse, 'hop length': d.hop_A, 'ESB steric only': d.ESB_steric_only, 'ESB electrostatic only': d.ESB_elec_only}
    g = d.material_id.to_numpy(); ug = np.unique(g); ix = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(SEED); B = {k: [] for k in desc}
    for _ in range(NB):
        t = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])
        for k, v in desc.items(): B[k].append(spearmanr(v.to_numpy()[t], y[t]).statistic)
    B = {k: np.array(v) for k, v in B.items()}
    rows = [{'descriptor': k, 'rho': spearmanr(v, y).statistic, 'lo95': np.quantile(B[k], .025), 'hi95': np.quantile(B[k], .975),
             'AUC': auc(low, -v.to_numpy())} for k, v in desc.items()]
    R = pd.DataFrame(rows); R.to_csv(OUT/'results.csv', index=False)
    for name, a, b in [('H1 combo − Δd_NEB', 'combo (NEB-free)', 'Δd at DFT-NEB TS'), ('H2 ESB − Δd_NEB', 'ESB (NEB-free)', 'Δd at DFT-NEB TS'),
                       ('H3 ESB − BVSE-NEB', 'ESB (NEB-free)', 'BVSE-NEB barrier')]:
        diff = B[a] - B[b]; lo, hi = np.quantile(diff, [.025, .975])
        summ[name] = {'point': float(spearmanr(desc[a], y).statistic - spearmanr(desc[b], y).statistic), 'lo95': float(lo), 'hi95': float(hi), 'pass': bool(lo > 0)}
    per = []
    for key, sub in [('chem', d.chem), ('split', d._split)]:
        for lvl in sorted(sub.unique()):
            h = d[sub == lvl]
            if len(h) < 30: continue
            lw = (h.em_dft < LOW).astype(int)
            r = {'by': key, 'level': lvl, 'n': len(h), 'materials': h.material_id.nunique()}
            for k in ['combo (NEB-free)', 'ESB (NEB-free)', 'Δd at DFT-NEB TS', 'BVSE-NEB barrier']:
                r[f'rho {k}'] = spearmanr(desc[k][h.index], h.em_dft).statistic
                if 0 < lw.sum() < len(lw): r[f'AUC {k}'] = auc(lw, -desc[k][h.index].to_numpy())
            per.append(r)
    P = pd.DataFrame(per); P.to_csv(OUT/'subgroups.csv', index=False)
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 260)
    print(json.dumps(summ, indent=1, default=float)); print(R.round(3).to_string(index=False)); print(P.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
