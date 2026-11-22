"""Round 10 evaluation of the Δd descriptor (protocol: experiments/dd_round10/protocol.md).

Run: experiments/feature_venv/bin/python -m src.dd_round10_eval            (real run, needs experiments/dd_round10/dd/*.json)
     experiments/feature_venv/bin/python -m src.dd_round10_eval --plumbing <outdir>
         (code test only: dd columns replaced by a transform of r_3D_A; results meaningless, never reported)
Models, seeds, folds and the group-bootstrap gain metric come from src.round9_checks (rounds 6-9).
"""
import json
import os
import sys
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(k, '1')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from .common import ROOT
from .round9_checks import COHORT, CONTROLS_STRUCT, MODELS, PHYS, gains, mae_table, run

DDIR = ROOT/'experiments/dd_round10/dd_fast'   # protocol D4: validated port output
SEEDS_STRUCT = (17, 42, 2026)
FAST = -4.0          # log10 sigma >= -4  ->  fast
CUT = 0.65           # paper screening cutoff, Å
NB = 5000


def load_cohort():
    c = pd.read_csv(COHORT); c['name'] = c.name.astype(str)
    status = {r['name']: r['status'] for r in json.loads(PHYS.read_text())['records']}
    c = c[c.name.map(status).isin(['unchanged', 'repaired'])].reset_index(drop=True)
    c['_id'] = c.name
    return c


def load_dd(names):
    rows, fails = [], []
    for n in names:
        per = []
        for s in SEEDS_STRUCT:
            p = DDIR/f'{n}_s{s}.json'
            if not p.exists(): fails.append((n, s, 'missing')); continue
            r = json.loads(p.read_text())
            if r['status'] != 'ok': fails.append((n, s, r.get('error', ''))); continue
            dp = {int(k): v for k, v in r['dim_path'].items()}
            per.append({'d3': dp.get(3, np.nan), 'd2': dp.get(2, np.nan), 'sec': r['seconds'],
                        'cat_min': min(r['path_dd_cation']) if r['path_dd_cation'] else np.nan})
        rows.append({'name': n, 'n_seeds_ok': len(per), 'seeds': per})
    return rows, fails


def features(rows):
    """Seed-level non-percolation -> column max (protocol), then average over seeds."""
    d3max = np.nanmax([p['d3'] for r in rows for p in r['seeds']])
    d2max = np.nanmax([p['d2'] for r in rows for p in r['seeds']])
    out, nonperc = [], {'3D': 0, '2D': 0}
    for r in rows:
        if not r['seeds']: continue
        d3 = [p['d3'] if np.isfinite(p['d3']) else d3max for p in r['seeds']]
        d2 = [p['d2'] if np.isfinite(p['d2']) else d2max for p in r['seeds']]
        nonperc['3D'] += any(not np.isfinite(p['d3']) for p in r['seeds'])
        nonperc['2D'] += any(not np.isfinite(p['d2']) for p in r['seeds'])
        out.append({'name': r['name'], 'dd_3D': float(np.mean(d3)), 'dd_2D': float(np.mean(d2)),
                    'dd_3D_seed_sd': float(np.std(d3)), 'n_seeds_ok': r['n_seeds_ok'],
                    'dd_pass': float(np.mean([v < CUT and np.isfinite(p['d3']) for v, p in zip(d3, r['seeds'])]) >= 0.5)})
    return pd.DataFrame(out), nonperc


def macro_aucpr(fast, score):
    return 50*(average_precision_score(fast, score)+average_precision_score(1-fast, -score))


def group_boot(c, stat, seed=61110):
    g = c.leakage_group_id.to_numpy(); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(NB):
        take = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        try: vals.append(stat(c.iloc[take]))
        except ValueError: continue
    return np.quantile(vals, .025), np.quantile(vals, .975)


def t1_t2(c, target, score_cols):
    """score_cols: name -> (column, sign) with sign so that larger score = predicted faster / lower barrier."""
    res = []
    y = c[target].to_numpy(float)
    for nm, (col, sgn) in score_cols.items():
        rho = spearmanr(c[col], y).statistic
        lo, hi = group_boot(c, lambda z: spearmanr(z[col], z[target]).statistic)
        row = {'target': target, 'score': nm, 'records': len(c), 'groups': c.leakage_group_id.nunique(),
               'spearman_raw_col_vs_target': rho, 'lo95': lo, 'hi95': hi}
        if target == 'log_target':
            fast = (y >= FAST).astype(int)
            row.update(fast_fraction=fast.mean(), macro_AUCPR=macro_aucpr(fast, sgn*c[col].to_numpy(float)))
            row['AUCPR_lo95'], row['AUCPR_hi95'] = group_boot(
                c, lambda z: macro_aucpr((z[target].to_numpy(float) >= FAST).astype(int), sgn*z[col].to_numpy(float)))
        res.append(row)
    return res


def t2_cutoff(c):
    fast = c.log_target >= FAST; passed = c.dd_pass.astype(bool)
    return {'fast_records': int(fast.sum()), 'pass_records': int(passed.sum()),
            'recall_fast_passing': float((fast & passed).sum()/max(fast.sum(), 1)),
            'precision_pass_is_fast': float((fast & passed).sum()/max(passed.sum(), 1)),
            'base_rate_fast': float(fast.mean())}


def t3(c, ycol, tag):
    d = c[c[ycol].notna()].reset_index(drop=True)
    y = d[ycol].to_numpy(float)
    frac = [x for x in d if x.startswith('fraction_')]; controls = frac+CONTROLS_STRUCT; cat = ['chemistry_class']
    modes = {'controls': (controls, cat, [], None),
             'controls+dd_3D': (controls+['dd_3D'], cat, [], None),
             'controls+dd_2D': (controls+['dd_2D'], cat, [], None),
             'controls+dd_3D+dd_pass': (controls+['dd_3D', 'dd_pass'], cat, [], None),
             'dd_only': (['dd_3D', 'dd_2D'], cat, [], None)}
    p = run(d, y, 'group', modes, ['median']+MODELS, tag)
    cand = ['controls+dd_3D', 'controls+dd_2D', 'controls+dd_3D+dd_pass']
    g = gains(p[p.model != 'median'], 'controls', cand, 9)
    # dd_only vs median: descriptive only
    pm = p[(p['mode'] == 'dd_only') | (p.model == 'median')].copy()
    pm.loc[pm.model == 'median', 'mode'] = 'median_baseline'
    desc = []
    for model in MODELS:
        z = pd.concat([pm[pm.model == model], pm[pm.model == 'median'].assign(model=model)])
        desc.append(gains(z, 'median_baseline', ['dd_only'], 1))
    return p, g, pd.concat(desc), len(d), d.leakage_group_id.nunique()


def main():
    plumbing = '--plumbing' in sys.argv
    out = ROOT/'experiments/dd_round10/results' if not plumbing else ROOT/sys.argv[sys.argv.index('--plumbing')+1]
    out.mkdir(parents=True, exist_ok=True)
    c = load_cohort()
    if plumbing:
        f = pd.DataFrame({'name': c.name, 'dd_3D': 1.5-c.r_3D_A, 'dd_2D': 1.4-c.r_2D_A, 'dd_3D_seed_sd': 0.0,
                          'n_seeds_ok': 3, 'dd_pass': (1.5-c.r_3D_A < CUT).astype(float)})
        nonperc, fails = {'3D': 0, '2D': 0}, []
    else:
        rows, fails = load_dd(c.name)
        f, nonperc = features(rows)
        f.to_csv(out/'dd_features.csv', index=False)
    excluded = sorted(set(c.name)-set(f.name))
    c = c.merge(f, on='name', validate='one_to_one').reset_index(drop=True)
    summ = {'plumbing_test': plumbing, 'records': len(c), 'groups': int(c.leakage_group_id.nunique()),
            'excluded_all_seeds_failed': excluded, 'seed_failures': len(fails), 'non_percolating_records': nonperc,
            'ea_records': int(c['Arrhenius Barrier (eV)'].notna().sum())}
    with threadpool_limits(limits=1):
        t1 = pd.DataFrame(t1_t2(c, 'log_target', {'neg_dd_3D': ('dd_3D', -1), 'neg_dd_2D': ('dd_2D', -1),
                                                   'r_3D_A (bottleneck-like)': ('r_3D_A', 1)})
                          + t1_t2(c[c['Arrhenius Barrier (eV)'].notna()].reset_index(drop=True), 'Arrhenius Barrier (eV)',
                                  {'dd_3D': ('dd_3D', 1), 'dd_2D': ('dd_2D', 1), 'r_3D_A': ('r_3D_A', -1)}))
        t1.to_csv(out/'T1_rank_and_classification.csv', index=False)
        summ['T2_cutoff'] = t2_cutoff(c)
        pS, gS, dS, nS, gpS = t3(c, 'log_target', 'sigma')
        pE, gE, dE, nE, gpE = t3(c, 'Arrhenius Barrier (eV)', 'ea')
    pd.concat([pS, pE]).to_csv(out/'T3_predictions.csv', index=False)
    G = pd.concat([gS.assign(target='log_sigma'), gE.assign(target='Ea')]); G.to_csv(out/'T3_gains.csv', index=False)
    D = pd.concat([dS.assign(target='log_sigma'), dE.assign(target='Ea')]); D.to_csv(out/'T3_dd_only_vs_median.csv', index=False)
    M = mae_table(pd.concat([pS, pE])); M.to_csv(out/'T3_mae.csv', index=False)
    summ.update({'T3_sigma_records': nS, 'T3_sigma_groups': gpS, 'T3_ea_records': nE, 'T3_ea_groups': gpE})
    for tgt, gg in G.groupby('target'):
        summ[f'T3_{tgt}_widened_positive'] = int((gg.widened_lo > 0).sum())
        summ[f'T3_{tgt}_models_passing_by_mode'] = gg[gg.widened_lo > 0].groupby('mode').model.nunique().to_dict()
    (out/'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    pd.set_option('display.width', 220)
    print(t1.round(3).to_string(index=False)); print(G.round(3).to_string(index=False))
    print(D.round(3).to_string(index=False)); print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()
