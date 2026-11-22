"""Round 11 (pre-registered: experiments/uma_neb/protocol.md): project descriptors vs UMA-NEB Li migration barriers.

Run: experiments/feature_venv/bin/python -W ignore -m src.uma_neb_round11            (features cached, then tests)
Inputs: experiments/uma_neb/si_csv/{S1_Li,S3_Li_all,S6}.csv (exported verbatim from the SI Excel files),
        data/external/uma_neb_figshare/umaneb_data.zip (NEB images), experiments/uma_neb/path_barriers.csv (path ids).
"""
import json
import os
import sys
import zipfile
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(k, '1')
from multiprocessing import Pool

import numpy as np
import pandas as pd
from ase import Atoms
from ase.geometry import minkowski_reduce
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .common import ROOT, chemistry, composition, composition_key
from .paper_factors_round6 import paper_features
from .periodic_topology_round5 import geometry_features
from .round9_checks import MODELS, gains, mae_table, run
from .uma_neb_inventory import read_poscar

OUT = ROOT/'experiments/uma_neb'
SI = OUT/'si_csv'
ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
LOW = 0.5
NB = 5000
AUTHOR = ['dd_struct_3D_S3', 'dd_path_min']
R5 = ['r_3D_A', 'Li_framework_clearance_mean_A', 'volume_per_atom_A3', 'Li_density_A3_inv']
R6 = ['Li_q6_mean', 'Li_q6_std', 'Li_first_shell_distortion', 'Li_CN_mean', 'Li_X_first_shell_mean_A',
      'Li_environment_entropy', 'Li_hop_graph_entropy_rate']
ALL = AUTHOR + R5 + R6
SIGN = {'dd_struct_3D_S3': -1, 'dd_path_min': -1, 'r_3D_A': 1, 'Li_framework_clearance_mean_A': 1,
        'volume_per_atom_A3': 1, 'Li_density_A3_inv': 1, 'Li_q6_mean': -1, 'Li_q6_std': 1,
        'Li_first_shell_distortion': 1, 'Li_CN_mean': -1, 'Li_X_first_shell_mean_A': 1,
        'Li_environment_entropy': 1, 'Li_hop_graph_entropy_rate': 1}
PATH_DD = ['dd(TS_d),all', 'distance_deviation-TS']


def key_dict(k):
    return {e: float(v) for e, v in (x.split(':') for x in k.split('|'))}


def reconstruct(icsd, path):
    z = zipfile.ZipFile(ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    _, f6, sp6, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())
    assert sp == sp6
    li = [i for i, s in enumerate(sp) if s == 'Li']
    df = f6 - f0; df -= np.round(df)
    disp = np.linalg.norm(df @ lat, axis=1)
    k = li[int(np.argmax(disp[li]))]
    a = Atoms(symbols=sp + ['Li'], scaled_positions=np.vstack([f0, f6[k]]) % 1.0, cell=lat, pbc=True)
    dmin = float(np.min(a.get_distances(len(a)-1, list(range(len(a)-1)), mic=True)))
    return a, float(disp[k]), dmin


def features(args):
    icsd, path, comp = args
    try:
        a, hop, dmin = reconstruct(icsd, path)
        cnt = {}
        for s in a.get_chemical_symbols(): cnt[s] = cnt.get(s, 0) + 1
        kr = key_dict(composition_key(' '.join(f'{e}{n}' for e, n in cnt.items())))
        ks = key_dict(composition_key(comp))
        ok = kr.keys() == ks.keys() and all(abs(kr[e]-ks[e]) < 1e-6 for e in kr)
        L = float(np.linalg.norm(minkowski_reduce(a.cell.array)[0], axis=1).max())
        grid = max(24, int(np.ceil(L/0.4)))
        out = {'icsd': icsd, 'path_used': path, 'hop_A': hop, 'added_Li_min_dist_A': dmin, 'atoms': len(a),
               'grid': grid, 'composition_matches_S1': ok}
        out.update(paper_features(a))
        out.update({k: v for k, v in geometry_features(a, grid=grid).items() if k not in ('grid', 'atoms')})
        return out
    except Exception as e:
        return {'icsd': icsd, 'path_used': path, 'error': repr(e)}


def macro_aucpr(low, score):
    return 50*(average_precision_score(low, score) + average_precision_score(1-low, -score))


def boot_rho(d, cols, ycol, gcol, seed=61110, nb=NB):
    """Group bootstrap of Spearman rho for many columns at once; returns array (nb, len(cols))."""
    g = d[gcol].to_numpy(); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    X = d[cols].to_numpy(float); y = d[ycol].to_numpy(float)
    rng = np.random.default_rng(seed); out = np.full((nb, len(cols)), np.nan)
    for b in range(nb):
        t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        ry = rankdata(y[t])
        for j in range(len(cols)):
            x = X[t, j]; m = np.isfinite(x)
            if m.sum() > 5: out[b, j] = np.corrcoef(rankdata(x[m]), rankdata(y[t][m]))[0, 1]
    return out


def boot_auc(d, col, ycol, gcol, sign, seed=61110, nb=NB):
    g = d[gcol].to_numpy(); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    x = sign*d[col].to_numpy(float); low = (d[ycol].to_numpy(float) < LOW).astype(int)
    rng = np.random.default_rng(seed); v = []
    for _ in range(nb):
        t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if 0 < low[t].sum() < len(t): v.append(macro_aucpr(low[t], x[t]))
    return np.quantile(v, .025), np.quantile(v, .975)


def build():
    s1 = pd.read_csv(SI/'S1_Li.csv'); s1['icsd'] = s1.ICSD.astype(str)
    # T0: path-level reading check
    low = (s1.Ea_KRA < LOW).astype(int)
    t0 = pd.DataFrame([{'column': c, 'paths': int(s1[c].notna().sum()),
                        'spearman_vs_Ea_KRA': spearmanr(s1[c], s1.Ea_KRA, nan_policy='omit').statistic,
                        'macro_AUCPR_low_lt_0.5eV': macro_aucpr(low[s1[c].notna()], -s1[c].dropna())}
                       for c in PATH_DD])
    pick = t0.loc[(t0['macro_AUCPR_low_lt_0.5eV']-80).abs().idxmin(), 'column']
    t0['chosen_as_author_path_dd'] = t0.column == pick
    S = s1.groupby('icsd').agg(Composition=('Composition', 'first'), n_paths=('Ea_KRA', 'size'),
                               E_min=('Ea_KRA', 'min'), E_med=('Ea_KRA', 'median'),
                               dd_path_min=(pick, 'min')).reset_index()
    s3 = pd.read_csv(SI/'S3_Li_all.csv'); s3['icsd'] = s3.ICSD.astype(str)
    S = S.merge(s3[['icsd', '3D-distance deviation']].rename(columns={'3D-distance deviation': 'dd_struct_3D_raw'}),
                on='icsd', how='left')
    S['in_S3'] = S.icsd.isin(set(s3.icsd))
    S['dd_struct_3D_nonperc'] = S.in_S3 & S.dd_struct_3D_raw.isna()     # in S3 but no 3D percolation within 7 Å
    S['dd_struct_3D_S3'] = S.dd_struct_3D_raw.where(~S.dd_struct_3D_nonperc, S.dd_struct_3D_raw.max())
    P = pd.read_csv(OUT/'path_barriers.csv', dtype={'icsd': str})
    first = P.groupby('icsd').path.min()
    cache = OUT/'structure_features.csv'
    if cache.exists():
        F = pd.read_csv(cache, dtype={'icsd': str})
    else:
        jobs = [(i, int(first[i]), c) for i, c in zip(S.icsd, S.Composition)]
        with Pool(5) as pool:
            F = pd.DataFrame(pool.map(features, jobs, chunksize=1))
        F.to_csv(cache, index=False)
    return t0, S, F


def main():
    t0, S, F = build()
    t0.to_csv(OUT/'T0_path_check.csv', index=False)
    d = S.merge(F, on='icsd', how='left')
    excl = d[d.get('error', pd.Series(index=d.index, dtype=object)).notna() | ~d.composition_matches_S1.fillna(False).astype(bool)]
    d = d.drop(excl.index).reset_index(drop=True)
    d['chem_system'] = d.Composition.map(lambda c: '-'.join(sorted(composition(c))))
    d['chemistry_class'] = d.Composition.map(chemistry)
    d['composition_id'] = d.Composition.map(composition_key)
    d['leakage_group_id'] = d.chem_system; d['_id'] = d.icsd
    els = sorted({e for c in d.Composition for e in composition(c)})
    fr = pd.DataFrame([{f'fraction_{e}': key_dict(composition_key(c)).get(e, 0.0) for e in els} for c in d.Composition])
    d = pd.concat([d, fr], axis=1)
    d.to_csv(OUT/'analysis_table.csv', index=False)
    summ = {'structures_in_S1': int(len(S)), 'excluded': excl[['icsd']].assign(
        reason=excl.get('error', pd.Series(index=excl.index, dtype=object)).fillna('composition mismatch')).to_dict('records'),
        'analysed': int(len(d)), 'groups_chem_system': int(d.chem_system.nunique()),
        'low_barrier_fraction_E_min': float((d.E_min < LOW).mean()),
        'dd_struct_3D_nonpercolating': int(d.dd_struct_3D_nonperc.sum()),
        'dd_struct_3D_missing_in_S3': int((~d.in_S3).sum()),
        'T0_chosen_path_dd_column': t0.loc[t0.chosen_as_author_path_dd, 'column'].item()}
    # T1
    a = 0.05/len(ALL); rows = []
    for tgt in ['E_min', 'E_med']:
        B = boot_rho(d, ALL, tgt, 'chem_system')
        for j, c in enumerate(ALL):
            m = d[c].notna()
            r = {'target': tgt, 'descriptor': c, 'set': 'author' if c in AUTHOR else 'round5' if c in R5 else 'round6',
                 'n': int(m.sum()), 'rho': spearmanr(d.loc[m, c], d.loc[m, tgt]).statistic,
                 'lo95': np.nanquantile(B[:, j], .025), 'hi95': np.nanquantile(B[:, j], .975),
                 'lo_bonf': np.nanquantile(B[:, j], a/2), 'hi_bonf': np.nanquantile(B[:, j], 1-a/2),
                 'sign_low_barrier': SIGN[c]}
            lowv = (d.loc[m, tgt] < LOW).astype(int)
            r['macro_AUCPR'] = macro_aucpr(lowv, SIGN[c]*d.loc[m, c])
            r['AUCPR_lo95'], r['AUCPR_hi95'] = boot_auc(d[m], c, tgt, 'chem_system', SIGN[c])
            r['bonf_excludes_0'] = bool(r['lo_bonf'] > 0 or r['hi_bonf'] < 0)
            rows.append(r)
    T1 = pd.DataFrame(rows); T1.to_csv(OUT/'T1_rank.csv', index=False)
    # T3: same descriptors against experimental log sigma (round-7 clean cohort)
    c7 = pd.read_csv(ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv')
    proj = R5 + R6
    B = boot_rho(c7, proj, 'log_target', 'leakage_group_id')
    t1m = T1[T1.target == 'E_min'].set_index('descriptor')
    T3 = pd.DataFrame([{'descriptor': c, 'rho_vs_E_min_computed': t1m.loc[c, 'rho'],
                        'computed_lo95': t1m.loc[c, 'lo95'], 'computed_hi95': t1m.loc[c, 'hi95'],
                        'computed_bonf_excludes_0': t1m.loc[c, 'bonf_excludes_0'],
                        'minus_rho_vs_log_sigma_experiment': -spearmanr(c7[c], c7.log_target, nan_policy='omit').statistic,
                        'experiment_lo95': -np.nanquantile(B[:, j], .975), 'experiment_hi95': -np.nanquantile(B[:, j], .025),
                        'experiment_records': int(c7[c].notna().sum()), 'experiment_groups': int(c7.leakage_group_id.nunique())}
                       for j, c in enumerate(proj)])
    T3.to_csv(OUT/'T3_vs_experiment.csv', index=False)
    # S6: UMA vs DFT
    s6 = pd.read_csv(SI/'S6.csv'); s6['icsd'] = s6.Material.astype(str)
    s6li = s6[s6.icsd.isin(set(S.icsd))]
    summ['S6_UMA_vs_DFT'] = {k: {'paths': len(z), 'MAE_eV': float((z['UMA_neb']-z['DFT-NEB']).abs().mean()),
                                 'spearman': float(spearmanr(z['UMA_neb'], z['DFT-NEB']).statistic)}
                             for k, z in [('all_ions', s6), ('Li_structures_in_S1', s6li)] if len(z) > 2}
    # T2
    frac = [c for c in d if c.startswith('fraction_')]; cat = ['chemistry_class']
    modes = {'controls': (frac, cat, [], None), '+round5': (frac+R5, cat, [], None),
             '+round6': (frac+R6, cat, [], None), '+author_dd': (frac+AUTHOR, cat, [], None),
             '+all13': (frac+ALL, cat, [], None)}
    y = d.E_min.to_numpy(float)
    with threadpool_limits(limits=1):
        p = run(d, y, 'group', modes, ['median']+MODELS, 'uma_neb_E_min')
    p.to_csv(OUT/'T2_predictions.csv', index=False)
    G = gains(p[p.model != 'median'], 'controls', [m for m in modes if m != 'controls'], 12)
    G = G.rename(columns={'group_gain_dex': 'group_gain_eV', 'base_group_MAE': 'base_group_MAE_eV'})
    G.to_csv(OUT/'T2_gains.csv', index=False); mae_table(p).to_csv(OUT/'T2_mae.csv', index=False)
    summ['T2_modes_passing_(>=2_models_widened_lo>0)'] = [m for m, g in G.groupby('mode') if (g.widened_lo > 0).sum() >= 2]
    summ['T1_passing_E_min'] = T1[(T1.target == 'E_min') & T1.bonf_excludes_0].descriptor.tolist()
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    pd.set_option('display.width', 250)
    for name, t in [('T0', t0), ('T1', T1), ('T2', G), ('T3', T3)]:
        print('==', name); print(t.round(3).to_string(index=False))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()
