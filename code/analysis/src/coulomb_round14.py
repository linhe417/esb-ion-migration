"""Round 14 (pre-registered: experiments/coulomb14/protocol.md): screened cation Coulomb repulsion beyond Δd,
NEB-TS and NEB-free versions, confirmed on structures not used in the round-13 E2 discovery.

Run: experiments/feature_venv/bin/python -W ignore -m src.coulomb_round14
"""
import json
import zipfile
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import ROOT
from .uma_neb_inventory import read_poscar

OUT = ROOT/'experiments/coulomb14'
SI = ROOT/'experiments/uma_neb/si_csv'
ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
IONS = ['Li', 'Na', 'K', 'Mg']
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}
RHOS = (1.0, 2.0, 3.0)
NS = 21
NB = 2000
SEED = 61116
OXI = json.loads((OUT/'oxidation.json').read_text())
CUT = {ion: pd.read_csv(SI/f'S5_{ion}.csv').set_index('Element')['1st_neigh_cutoff'].to_dict() for ion in IONS}


def dists(frac_atoms, frac_x, lat):
    """frac_x: (m,3) -> (m, n_atoms) minimum-image distances."""
    d = frac_atoms[None, :, :] - frac_x[:, None, :]; d -= np.round(d)
    return np.linalg.norm(d @ lat, axis=-1)


def ref_mean(D, sp, k, cut):
    """mean distance to species-j neighbours within cutoff, per element (row D: distances from one position)."""
    out = {}
    for e in set(sp):
        c = cut.get(e)
        if c is None or not np.isfinite(c): continue
        m = (sp == e); m[k] = False
        v = D[m]; v = v[v <= c]
        if len(v): out[e] = float(v.mean())
    return out


def nearest(D, sp, k):
    out = {}
    for e in set(sp):
        m = (sp == e); m[k] = False
        if m.any(): out[e] = D[..., m].min(axis=-1)
    return out


def coulomb(D, q, mask, rho):
    """D: (m, n) distances; returns (m,) screened Coulomb sum over atoms in mask."""
    Dm = D[:, mask]; return (q[mask][None, :]*erfc(Dm/rho)/Dm).sum(1)


def path_features(args):
    icsd, path, ion = args
    z = zipfile.ZipFile(ZIP)
    E = []
    imgs = {}
    for i in range(7):
        imgs[i] = read_poscar(z.read(f'S1_data/{icsd}_{path}_{i}_relax').decode())
    lat, f0, sp_l, _ = imgs[0]; f6 = imgs[6][1]; sp = np.array(sp_l)
    cand = np.where(sp == ion)[0]
    dfa = f6 - f0; dfa -= np.round(dfa)
    k = int(cand[np.argmax(np.linalg.norm(dfa[cand] @ lat, axis=1)[...])])
    f6u = f0 + dfa; fmid = f0 + 0.5*dfa
    return lat, sp, k, f0, f6u, fmid, imgs


def compute(args):
    icsd, path, ion, t = args
    try:
        lat, sp, k, f0, f6u, fmid, imgs = path_features((icsd, path, ion))
        ft = imgs[t][1]; dt = ft[k] - f0[k]; dt -= np.round(dt); xts = f0[k] + dt
        xis, xfs = f0[k], f6u[k]
        cut = CUT[ion]; ox = OXI[icsd]
        q = np.array([ox.get(e, 0.0) for e in sp]); cat = np.array([e not in ANIONS for e in sp]); cat[k] = False
        mob = sp == ion
        rec = {'icsd': icsd, 'path': path, 'ion': ion}
        # --- author-style Δd at the NEB TS position, unrelaxed (midpoint) framework
        Dis = dists(f0, xis[None], lat)[0]; Dfs = dists(f6u, xfs[None], lat)[0]
        ris, rfs = ref_mean(Dis, sp, k, cut), ref_mean(Dfs, sp, k, cut)
        ref = {e: np.mean([v for v in (ris.get(e), rfs.get(e)) if v is not None]) for e in set(ris) | set(rfs)}
        Dts = dists(fmid, xts[None], lat)[0]
        nts = nearest(Dts, sp, k)
        rec['dd_TS'] = max(ref[e] - nts[e] for e in ref if e in nts) if ref else np.nan
        # --- NEB-free: framework F0, straight path
        xs = xis[None] + np.linspace(0, 1, NS)[:, None]*(xfs - xis)[None]
        Dl = dists(f0, xs, lat)
        r0, r1 = ref_mean(Dl[0], sp, k, cut), ref_mean(Dl[-1], sp, k, cut)
        refl = {e: np.mean([v for v in (r0.get(e), r1.get(e)) if v is not None]) for e in set(r0) | set(r1)}
        nl = nearest(Dl, sp, k)
        rec['dd_lin'] = max(float(np.max(refl[e] - nl[e])) for e in refl if e in nl) if refl else np.nan
        # --- Coulomb variants
        for rho, inc in product(RHOS, (False, True)):
            mask = cat & (inc | ~mob)
            if not mask.any():
                continue
            tag = f'r{rho:g}_{"withmob" if inc else "nomob"}'
            e_is = coulomb(Dis[None], q, mask, rho)[0]; e_fs = coulomb(Dfs[None], q, mask, rho)[0]
            e_ts = coulomb(Dts[None], q, mask, rho)[0]
            rec[f'Ec_TS_{tag}'] = float(e_ts - (e_is + e_fs)/2)
            el = coulomb(Dl, q, mask, rho)
            rec[f'Ec_lin_{tag}'] = float(el.max() - (el[0] + el[-1])/2)
            # ablations on the straight path
            ones = np.where(mask, 1.0, 0.0)
            ec = coulomb(Dl, ones, mask, rho); rec[f'count_lin_{tag}'] = float(ec.max() - (ec[0] + ec[-1])/2)
            Dm = np.where(mask[None, :], Dl, np.inf); j = Dm.argmin(1); rr = Dm[np.arange(NS), j]
            en = q[j]*erfc(rr/rho)/rr; rec[f'nearest_lin_{tag}'] = float(en.max() - (en[0] + en[-1])/2)
        return rec
    except Exception as e:
        return {'icsd': icsd, 'path': path, 'ion': ion, 'error': repr(e)}


def resid(v, z):
    rv, rz = rankdata(v), rankdata(z); X = np.c_[np.ones(len(rv)), rz]
    return rv - X @ np.linalg.lstsq(X, rv, rcond=None)[0]


def partial(x, y, z):
    return float(np.corrcoef(resid(x, z), resid(y, z))[0, 1])


def macro_auc(low, s):
    return 50*(average_precision_score(low, s) + average_precision_score(1-low, -s))


def cv_auc(X, low, g):
    pred = np.zeros(len(low))
    for tr, te in GroupKFold(5).split(X, low, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], low[tr]); pred[te] = m.predict_proba(X[te])[:, 1]
    return macro_auc(low, pred)


def evaluate(z, ion, dd, ec):
    z = z[[dd, ec, 'E_KRA', 'icsd']].dropna().reset_index(drop=True)
    y = z.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int); g = z.icsd.to_numpy()
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(SEED); b = []
    for _ in range(NB):
        t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); zz = z.iloc[t]
        b.append(partial(zz[ec], zz.E_KRA, zz[dd]))
    a_dd = cv_auc(z[[dd]].to_numpy(float), low, g); a_both = cv_auc(z[[dd, ec]].to_numpy(float), low, g)
    return {'paths': len(z), 'structures': len(ug), 'rho_dd': spearmanr(z[dd], y).statistic, 'rho_ec': spearmanr(z[ec], y).statistic,
            'partial': partial(z[ec], y, z[dd]), 'lo95': float(np.quantile(b, .025)), 'hi95': float(np.quantile(b, .975)),
            'AUC_dd': a_dd, 'AUC_dd+ec': a_both, 'AUC_gain': a_both - a_dd}


def main():
    P = pd.read_csv(ROOT/'experiments/transfer_desc/paths.csv', dtype={'icsd': str})
    if 'error' not in P: P['error'] = np.nan
    P = P[P.error.isna() & ~(P.min_dist_mid_A < 0.8)]
    cache = OUT/'features.csv'
    if cache.exists():
        F = pd.read_csv(cache, dtype={'icsd': str})
    else:
        jobs = [(r.icsd, int(r.path), r.ion, int(r.ts_image)) for r in P.itertuples()]
        with Pool(5) as pool:
            F = pd.DataFrame(pool.map(compute, jobs, chunksize=8))
        F.to_csv(cache, index=False)
    d = P[['icsd', 'path', 'ion', 'E_KRA', 'hop_A']].merge(F, on=['icsd', 'path', 'ion'])
    if 'error' in d: d = d[d.error.isna()]
    pairs = pd.read_csv(ROOT/'experiments/transfer_desc/E1_matched_pairs.csv', dtype={'icsd': str})
    disc = set(zip(pairs.ion, pairs.icsd)); d['set'] = ['discovery' if (i, s) in disc else 'confirmation' for i, s in zip(d.ion, d.icsd)]
    summ = {'paths': len(d), 'by_set': {f'{a}|{b}': int(n) for (a, b), n in d.groupby(['set', 'ion']).size().items()}}
    # --- validation on the discovery set against S1 (pair rows by sorted KRA inside each structure)
    V = []
    for ion in IONS:
        s1 = pd.read_csv(SI/f'S1_{ion}.csv'); s1['icsd'] = s1.ICSD.astype(str)
        for ic, g in s1.groupby('icsd'):
            q = d[(d.icsd == ic) & (d.ion == ion)]
            if (ion, ic) not in disc or len(q) != len(g): continue
            for (_, a), (_, b) in zip(g.sort_values('Ea_KRA', kind='stable').iterrows(), q.sort_values('E_KRA', kind='stable').iterrows()):
                V.append({'ion': ion, 'S1_dd': a['dd(TS_d),all'], 'S1_bvse_cat': a['BVSE-cation-KRA'], **b.to_dict()})
    V = pd.DataFrame(V); V.to_csv(OUT/'validation_pairs.csv', index=False)
    ecs = [c for c in d if c.startswith('Ec_TS_')]
    val = {'dd_TS_pearson_vs_S1': {ion: float(np.corrcoef(g.S1_dd, g.dd_TS)[0, 1]) for ion, g in V.groupby('ion')},
           'Ec_TS_pearson_vs_S1_BVSE_cation': {c: {ion: float(np.corrcoef(g.S1_bvse_cat, g[c])[0, 1]) for ion, g in V.dropna(subset=[c]).groupby('ion')} for c in ecs}}
    best = max(ecs, key=lambda c: np.mean(list(val['Ec_TS_pearson_vs_S1_BVSE_cation'][c].values())))
    tag = best.replace('Ec_TS_', ''); val['frozen_variant'] = tag
    summ['validation'] = val
    # --- tests
    rows = []
    for st in ['confirmation', 'discovery']:
        for ion in IONS:
            z = d[(d.set == st) & (d.ion == ion)]
            for level, dd, ec in [('NEB_free', 'dd_lin', f'Ec_lin_{tag}'), ('NEB_TS', 'dd_TS', f'Ec_TS_{tag}'),
                                  ('ablation_nearest_charge', 'dd_lin', f'nearest_lin_{tag}'),
                                  ('ablation_count_only', 'dd_lin', f'count_lin_{tag}')]:
                rows.append({'set': st, 'ion': ion, 'level': level, **evaluate(z, ion, dd, ec)})
    R = pd.DataFrame(rows); R.to_csv(OUT/'results.csv', index=False)
    for level in ['NEB_free', 'NEB_TS']:
        c = R[(R.set == 'confirmation') & (R.level == level)]
        ok = ((c.lo95 > 0) & (c.AUC_gain >= 2)).sum()
        summ[f'PASS_{level}(>=3 ions: partial lo95>0 and AUC gain>=2)'] = {'ions_ok': int(ok), 'pass': bool(ok >= 3)}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    pd.set_option('display.width', 250)
    print(json.dumps(summ, indent=1, default=str)[:3000])
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
