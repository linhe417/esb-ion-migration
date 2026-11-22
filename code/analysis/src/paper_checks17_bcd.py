"""Round 17b-d (descriptive; experiments/paper_checks17/protocol.md).
Run: experiments/feature_venv/bin/python -W ignore -m src.paper_checks17_bcd
"""
import json, zipfile
from itertools import product
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import erfc
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from .common import ROOT
from .uma_neb_inventory import read_poscar
from .c2_fast import _offsets, NSLICE, RHO, LAM
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION

OUT = ROOT/'experiments/paper_checks17'; ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
SH = np.array(list(product((-1, 0, 1), repeat=3)))
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}


def ts_job(a):
    icsd, path, ion, t = a
    z = zipfile.ZipFile(ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]; ft = read_poscar(z.read(f'S1_data/{icsd}_{path}_{t}_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    dt = ft[k] - f0[k]; dt -= np.round(dt)
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; xts = (f0[k] + dt) @ lat; H = x1 - x0
    keep = np.arange(len(sp)) != k
    cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
    mid = 0.5*(x0 + x1); near = np.linalg.norm(cart - mid, axis=1) <= 0.5*np.linalg.norm(H) + 8.0
    cart, el = cart[near], el[near]
    ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
    d0 = np.linalg.norm(cart - x0, axis=1); d1 = np.linalg.norm(cart - x1, axis=1); rref = np.full(len(el), np.nan)
    for e in set(el):
        c = CUT[ion].get(e)
        if c is None or not np.isfinite(c): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= c], d1[m][d1[m] <= c]])
        if len(v): rref[m] = v.mean()
    # Δd_lin: point of largest contraction on the straight line
    s_lin = np.linspace(0, 1, 21); P = x0 + s_lin[:, None]*H; D = np.linalg.norm(P[:, None] - cart[None], axis=-1)
    contr = np.full(len(s_lin), -np.inf)
    for e in set(el):
        m = (el == e) & np.isfinite(rref)
        if m.any(): contr = np.maximum(contr, rref[m][0] - D[:, m].min(1))
    p_dd = P[int(np.argmax(contr))]
    # C2: the min point on the highest slice
    u = H/np.linalg.norm(H); off = _offsets(u); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    pts = np.vstack([x0 + s*H + off for s in sl]); D2 = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3)
    ok = np.isfinite(rref)
    E = Q_ION[ion]*(q[cat][None]*erfc(D2[:, cat]/RHO)/D2[:, cat]).sum(1) + LAM*(np.clip(rref[ok][None] - D2[:, ok], 0, None)**2).sum(1)
    g = E.reshape(NSLICE, len(off)); si = int(np.argmax(g.min(1))); p_c2 = pts[si*len(off) + int(np.argmin(g[si]))]
    return {'icsd': icsd, 'path': path, 'ion': ion, 'hop': float(np.linalg.norm(H)),
            'err_mid': float(np.linalg.norm(mid - xts)), 'err_dd_lin': float(np.linalg.norm(p_dd - xts)), 'err_C2': float(np.linalg.norm(p_c2 - xts)),
            'ts_offaxis': float(np.linalg.norm((xts - x0) - np.dot(xts - x0, u)*u))}


def macro_auc(low, s): return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))


def main():
    P = pd.read_csv(ROOT/'experiments/transfer_desc/paths.csv', dtype={'icsd': str})
    if 'error' not in P: P['error'] = np.nan
    P = P[P.error.isna() & ~(P.min_dist_mid_A < 0.8)]
    with Pool(5) as p: T = pd.DataFrame(p.map(ts_job, [(r.icsd, int(r.path), r.ion, int(r.ts_image)) for r in P.itertuples()], chunksize=16))
    T.to_csv(OUT/'17b_ts_location.csv', index=False)
    print('== 17b TS location error (Å), median [IQR]; ts_offaxis = how far the NEB TS lies off the straight line')
    for ion, g in T.groupby('ion'):
        print(f"  {ion} n={len(g)}: " + '  '.join(f"{c[4:]} {g[c].median():.2f} [{g[c].quantile(.25):.2f}-{g[c].quantile(.75):.2f}]" for c in ['err_mid', 'err_dd_lin', 'err_C2']) +
              f"  | NEB TS off-axis median {g.ts_offaxis.median():.2f}; C2 closest in {np.mean(g.err_C2 < g[['err_mid','err_dd_lin']].min(1))*100:.0f}% of paths")
    # 17c/d: single-descriptor table on the discovery subset
    C2 = pd.read_csv(ROOT/'experiments/surrogate15/features.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'C2_r1.5_deq_l0.1', 'hop_A']]
    rows = []
    for ion in ['Li', 'Na', 'K', 'Mg']:
        s1 = pd.read_csv(ROOT/f'experiments/uma_neb/si_csv/S1_{ion}.csv'); s1['icsd'] = s1.ICSD.astype(str)
        pairs = []
        for ic, g in s1.groupby('icsd'):
            q = P[(P.icsd == ic) & (P.ion == ion)]
            if len(q) != len(g) or not np.allclose(np.sort(q.E_KRA), np.sort(g.Ea_KRA), atol=2e-3): continue
            gs = g.sort_values('Ea_KRA', kind='stable').reset_index(drop=True); qs = q.sort_values('E_KRA', kind='stable').reset_index(drop=True)
            gs['path'] = qs.path.values; pairs.append(gs)
        z = pd.concat(pairs).merge(C2, on=['icsd', 'path'], how='left'); y = z.Ea_KRA.to_numpy(); low = (y < THR[ion]).astype(int)
        cols = [c for c in z if c not in ('ICSD', 'Composition', 'Ea_KRA', 'Ea', 'icsd', 'path', 'ion') and pd.api.types.is_numeric_dtype(z[c])]
        for c in cols:
            m = z[c].notna()
            if m.sum() < 30 or z.loc[m, c].nunique() < 5: continue
            r = spearmanr(z.loc[m, c], y[m]).statistic; sgn = 1 if r >= 0 else -1
            rows.append({'ion': ion, 'descriptor': c, 'paths': int(m.sum()), 'rho': r, 'AUC': macro_auc(low[m], -sgn*z.loc[m, c].to_numpy())})
    R = pd.DataFrame(rows); R.to_csv(OUT/'17c_single_descriptors.csv', index=False)
    piv = R.pivot(index='descriptor', columns='ion', values='AUC'); piv['mean_AUC'] = piv.mean(1); piv = piv.sort_values('mean_AUC', ascending=False)
    pd.set_option('display.width', 220)
    print('\n== 17c single-descriptor macro AUC-PR on the discovery subset (authors KRA); top 15')
    print(piv.head(15).round(1).to_string())
    print('\n== 17d TS vs KRA formalism and Δd components (mean AUC over ions)')
    want = ['dd(TS_d),all', 'dd(TS_d)  - Cation', 'dd(TS_d) - anion', 'dd(TS_d) - framework_cation', 'distance_deviation-TS', 'distance_deviation-KRA',
            'BVSE-TS', 'BVSE-KRA', 'BVSE-cation-TS', 'BVSE-cation-KRA', 'BVS-TS', 'BVS-KRA', 'bottleneck_radius-TS', 'bottleneck_radius-KRA', 'C2_r1.5_deq_l0.1', 'hop_A']
    print(piv.reindex([w for w in want if w in piv.index]).round(1).to_string())
    print('rank of C2 among', len(piv), 'descriptors by mean AUC:', list(piv.index).index('C2_r1.5_deq_l0.1') + 1)


if __name__ == '__main__':
    main()
