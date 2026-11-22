"""Round 24 (pre-registered: experiments/accumulation24/protocol.md): controlled comparison of the ESB accumulation (steric sum) with Δd.
Every variant uses the same point, the same unrelaxed initial-state framework and the authors' mean end-site references; no electrostatics.
Run: experiments/feature_venv/bin/python -W ignore -m src.accumulation24
"""
import json
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata

from .common import ROOT
from .uma_neb_inventory import read_poscar
from .c2_fast import _offsets, NSLICE, RHO, LAM
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from . import litraj20 as L20
from .neighbour23 import SH, refs, grid, UMA_ZIP

OUT = ROOT/'experiments/accumulation24'
NB, SEED = 2000, 61190
V = ['v1_dd_max', 'v2_sum_el_lin', 'v3_sum_el_sq', 'v4_sum_all_lin', 'v5_sum_all_sq', 'v6_sum_all_sq_kra']
IONS = ['Li', 'Na', 'K', 'Mg']


def forms(P, cart, el, rref):
    """Rows of P: points. Returns dict of arrays (one value per point) for variants 1-5."""
    D = np.maximum(np.linalg.norm(P[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    ce = []
    for e in sorted(set(el[ok])):
        m = el == e; ce.append(rref[m][0] - D[:, m].min(1))
    ce = np.array(ce).T if ce else np.zeros((len(P), 1)); cep = np.clip(ce, 0, None)
    C = np.clip(rref[ok][None] - D[:, ok], 0, None)
    return {'v1_dd_max': ce.max(1), 'v2_sum_el_lin': cep.sum(1), 'v3_sum_el_sq': (cep**2).sum(1),
            'v4_sum_all_lin': C.sum(1), 'v5_sum_all_sq': (C**2).sum(1)}


def evaluate(x0, x1, pts_named, cart, el, rref):
    names = list(pts_named); P = np.vstack([x0, x1] + [pts_named[n] for n in names]); f = forms(P, cart, el, rref); out = {}
    for i, n in enumerate(names):
        for v in V[:5]: out[f'{v}@{n}'] = float(f[v][2 + i])
        out[f'v6_sum_all_sq_kra@{n}'] = float(f['v5_sum_all_sq'][2 + i] - 0.5*(f['v5_sum_all_sq'][0] + f['v5_sum_all_sq'][1]))
    return out


def esb_ts(x0, H, cart, el, rref, q, cat, qm):
    pts, no = grid(x0, H)
    D = np.maximum(np.linalg.norm(pts[:, None] - cart[None], axis=-1), 1e-3); ok = np.isfinite(rref)
    E = qm*(q[cat][None]*erfc(D[:, cat]/RHO)/D[:, cat]).sum(1) + LAM*(np.clip(rref[ok][None] - D[:, ok], 0, None)**2).sum(1)
    g = E[2:].reshape(NSLICE, no); si = int(np.argmax(g.min(1))); return pts[2 + si*no + int(np.argmin(g[si]))]


def uma_job(a):
    icsd, path, ion, ts = a
    try:
        z = zipfile.ZipFile(UMA_ZIP)
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
        ft = read_poscar(z.read(f'S1_data/{icsd}_{path}_{ts}_relax').decode())[1]
        sp = np.array(sp); cand = np.where(sp == ion)[0]
        df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
        x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; H = x1 - x0; L = np.linalg.norm(H)
        dt = ft[k] - f0[k]; dt -= np.round(dt); xts = x0 + dt @ lat
        keep = np.arange(len(sp)) != k
        cart = ((f0[keep][None] + SH[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH))
        near = np.linalg.norm(cart - 0.5*(x0 + x1), axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
        rref = refs(cart, el, x0, x1, CUT[ion])
        return {'icsd': icsd, 'path': path, 'ion': ion,
                **evaluate(x0, x1, {'NEB_TS': xts, 'ESB_TS': esb_ts(x0, H, cart, el, rref, q, cat, Q_ION[ion])}, cart, el, rref)}
    except Exception as ex:
        return {'icsd': icsd, 'path': path, 'ion': ion, 'error': repr(ex)}


def litraj_job(edge):
    try:
        z = zipfile.ZipFile(L20.ZIP)
        init = L20.read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode()); rel = L20.read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
        lat, sp, p0, _ = init[0]; k, x0, x1 = L20.mover(init)
        E = np.array([f[3] for f in rel]); t = int(np.argmax(E)); inv = np.linalg.inv(rel[t][0])
        dts = (rel[t][2][k] - x0) @ inv; dts -= np.round(dts); xts = x0 + dts @ rel[t][0]
        H = x1 - x0; L = float(np.linalg.norm(H)); mid = 0.5*(x0 + x1); keep = np.arange(len(sp)) != k
        cart, nimg = L20.cloud(lat, p0[keep], 0.5*L + 1.5 + 6.5 + 1.0); el = np.tile(sp[keep], nimg)
        near = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + 1.5 + 6.5; cart, el = cart[near], el[near]
        ox = L20.OXI[edge]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in L20.ANIONS for e in el])
        rref = refs(cart, el, x0, x1, L20.CUT)
        return {'edge_id': edge, **evaluate(x0, x1, {'NEB_TS': xts, 'ESB_TS': esb_ts(x0, H, cart, el, rref, q, cat, 1.0)}, cart, el, rref)}
    except Exception as ex:
        return {'edge_id': edge, 'error': repr(ex)}


def _sp(a, b):
    m = np.isfinite(a) & np.isfinite(b); a, b = a[m], b[m]
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]) if len(a) >= 5 and np.ptp(a) > 0 else np.nan


def pooled(d, col, y, idx=None):
    v, yy, io = d[col].to_numpy(float), d[y].to_numpy(float), d.ion.to_numpy()
    if idx is not None: v, yy, io = v[idx], yy[idx], io[idx]
    r = [(_sp(v[io == i], yy[io == i]), int((io == i).sum())) for i in np.unique(io)]
    r = [(a, n) for a, n in r if np.isfinite(a)]; return sum(a*n for a, n in r)/sum(n for _, n in r)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    Vp = pd.read_csv(ROOT/'experiments/coulomb14/validation_pairs.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'S1_dd']]
    P = pd.read_csv(ROOT/'experiments/transfer_desc/paths.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'ts_image']]
    d = d.merge(Vp, on=['icsd', 'path', 'ion'], how='left').merge(P, on=['icsd', 'path', 'ion'], how='left')
    fu = OUT/'features_uma.csv'
    if fu.exists(): F = pd.read_csv(fu, dtype={'icsd': str})
    else:
        args = [(r.icsd, int(r.path), r.ion, int(r.ts_image)) for r in d.itertuples() if np.isfinite(r.ts_image)]
        with Pool(5) as p: F = pd.DataFrame(p.map(uma_job, args, chunksize=16))
        F.to_csv(fu, index=False)
    lt = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    fl = OUT/'features_litraj.csv'
    if fl.exists(): G = pd.read_csv(fl)
    else:
        with Pool(5) as p: G = pd.DataFrame(p.map(litraj_job, lt.edge_id.tolist(), chunksize=8))
        G.to_csv(fl, index=False)
    d = d.merge(F, on=['icsd', 'path', 'ion']); lt = lt.merge(G, on='edge_id').assign(ion='Li')
    disc = d[d.S1_dd.notna()]
    summ = {'errors_uma': int(F.error.notna().sum()) if 'error' in F else 0, 'errors_litraj': int(G.error.notna().sum()) if 'error' in G else 0,
            'uma_paths': len(d), 'litraj_hops': len(lt),
            'check: our Δd@NEB_TS vs authors S1 Δd (Pearson, discovery)': float(np.corrcoef(disc['v1_dd_max@NEB_TS'], disc.S1_dd)[0, 1]),
            'check: our Δd@NEB_TS vs round-20 dd_NEB (Spearman, LiTraj)': _sp(lt['v1_dd_max@NEB_TS'].to_numpy(), lt.dd_NEB.to_numpy()),
            'check: v6@ESB_TS vs round-20 ESB steric only (Spearman, LiTraj)': _sp(lt['v6_sum_all_sq_kra@ESB_TS'].to_numpy(), lt.ESB_steric_only.to_numpy())}
    sets = [('UMA final (held-out)', d[d.split == 'final'].reset_index(drop=True), 'E_KRA', 'icsd'),
            ('UMA discovery (authors KRA)', disc.reset_index(drop=True), 'E_KRA', 'icsd'),
            ('LiTraj (DFT)', lt.reset_index(drop=True), 'em_dft', 'material_id')]
    steps = {'total v5 − v1': ('v5_sum_all_sq', 'v1_dd_max'), 'max→sum over elements (v2 − v1)': ('v2_sum_el_lin', 'v1_dd_max'),
             'linear→squared, nearest (v3 − v2)': ('v3_sum_el_sq', 'v2_sum_el_lin'), 'nearest→all atoms, squared (v5 − v3)': ('v5_sum_all_sq', 'v3_sum_el_sq'),
             'nearest→all atoms, linear (v4 − v2)': ('v4_sum_all_lin', 'v2_sum_el_lin'), 'end-site subtraction (v6 − v5)': ('v6_sum_all_sq_kra', 'v5_sum_all_sq')}
    rows, srows = [], []
    for nm, s, y, gcol in sets:
        g = s[gcol].to_numpy(); ug = np.unique(g); ix = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(SEED)
        for loc in ['NEB_TS', 'ESB_TS']:
            r = {'set': nm, 'location': loc, 'n': len(s)}
            for v in V:
                r[v] = pooled(s, f'{v}@{loc}', y)
                for ion in sorted(s.ion.unique()): r[f'{v} [{ion}]'] = _sp(s.loc[s.ion == ion, f'{v}@{loc}'].to_numpy(float), s.loc[s.ion == ion, y].to_numpy(float))
            rows.append(r)
            B = {k: [] for k in steps}
            for _ in range(NB):
                t = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])
                pr = {v: pooled(s, f'{v}@{loc}', y, t) for v in V}
                for k, (a, b) in steps.items(): B[k].append(pr[a] - pr[b])
            for k, (a, b) in steps.items():
                lo, hi = np.quantile(B[k], [.025, .975])
                srows.append({'set': nm, 'location': loc, 'step': k, 'point': r[a] - r[b], 'lo95': lo, 'hi95': hi})
    R = pd.DataFrame(rows); S = pd.DataFrame(srows); R.to_csv(OUT/'ladder_rho.csv', index=False); S.to_csv(OUT/'steps.csv', index=False)
    h = S[(S.location == 'NEB_TS') & (S.step == 'total v5 − v1')].set_index('set')
    summ['H_acc UMA final'] = h.loc['UMA final (held-out)'].to_dict(); summ['H_acc LiTraj'] = h.loc['LiTraj (DFT)'].to_dict()
    summ['H_acc pass'] = bool(h.loc['UMA final (held-out)', 'lo95'] > 0 and h.loc['LiTraj (DFT)', 'lo95'] > 0)
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
    print(json.dumps(summ, indent=1, default=float)); print(R[['set', 'location', 'n'] + V].round(3).to_string(index=False))
    print(R[[c for c in R.columns if '[' in c or c in ('set', 'location')]].round(3).to_string(index=False))
    print(S.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
