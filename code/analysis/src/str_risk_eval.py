"""STR risk check, step 3: pre-registered tests (experiments/str_risk/protocol.md).

Run: experiments/feature_venv/bin/python -W ignore -m src.str_risk_eval
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .common import ROOT

OUT = ROOT/'experiments/str_risk'
NB = 5000
SEED = 61114


def resid(v, *zs):
    rv = rankdata(v); X = np.column_stack([np.ones(len(rv))] + [rankdata(z) for z in zs])
    return rv - X @ np.linalg.lstsq(X, rv, rcond=None)[0]


def partial(x, y, *zs):
    return float(np.corrcoef(resid(x, *zs), resid(y, *zs))[0, 1])


def boot(d, fn, gcol='chem_system'):
    g = d[gcol].to_numpy(); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(SEED); v = []
    for _ in range(NB):
        t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        v.append(fn(d.iloc[t]))
    return float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))


def load_runs():
    rows = []
    for p in (OUT/'json').glob('*.json'):
        r = json.loads(p.read_text()); dp = {int(k): v for k, v in (r.get('dim_path') or {}).items()}
        rows.append({'set': r['set'], 'name': r['name'], 'amp': r['amp'], 'rep': r['rep'], 'status': r['status'],
                     'dd3': dp.get(3, np.nan), 'seconds': r['seconds'], 'atoms': r.get('atoms')})
    return pd.DataFrame(rows)


def str_table(runs):
    ok = runs[runs.status == 'ok'].copy()
    cap = ok.dd3.max(); ok['nonperc'] = ok.dd3.isna(); ok['dd3'] = ok.dd3.fillna(cap)
    base = ok[ok.amp == 0].set_index('name').dd3
    rows = []
    for n, g in ok[ok.amp > 0].groupby('name'):
        if n not in base: continue
        r = {'name': n, 'dd3_0': base[n]}
        for a, q in g.groupby('amp'):
            r[f'STR_{a:.2f}'] = q.dd3.mean() - base[n]; r[f'SD_{a:.2f}'] = q.dd3.std(ddof=0); r[f'nonperc_{a:.2f}'] = int(q.nonperc.sum())
        rows.append(r)
    return pd.DataFrame(rows), cap, int(ok.nonperc.sum())


def main():
    runs = load_runs()
    summ = {'runs': len(runs), 'errors': runs[runs.status != 'ok'][['name', 'amp', 'rep']].values.tolist()[:20],
            'n_errors': int((runs.status != 'ok').sum()),
            'seconds_median': float(runs.seconds.median()), 'seconds_p95': float(runs.seconds.quantile(.95))}
    neb, cap, nnp = str_table(runs[runs.set == 'neb']); summ['neb_nonpercolating_runs_capped'] = nnp
    at = pd.read_csv(ROOT/'experiments/uma_neb/analysis_table.csv', dtype={'icsd': str})
    s1 = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S1_Li.csv'); s1['icsd'] = s1.ICSD.astype(str)
    ce = s1.groupby('icsd').agg(channel_expansion=('perc_channel_expansion', 'mean'))
    d = neb.rename(columns={'name': 'icsd'}).merge(at[['icsd', 'chem_system', 'E_med', 'E_min', 'n_paths', 'dd_struct_3D_S3']], on='icsd') \
           .merge(ce, left_on='icsd', right_index=True, how='left')
    d['log_n_paths'] = np.log(d.n_paths)
    d.to_csv(OUT/'str_neb_table.csv', index=False)
    summ['structures'] = len(d); summ['groups'] = int(d.chem_system.nunique())
    # Risk 1 (primary)
    p = partial(d.STR_0_10 if 'STR_0_10' in d else d['STR_0.10'], d.E_med, d.dd3_0)
    lo, hi = boot(d, lambda z: partial(z['STR_0.10'], z.E_med, z.dd3_0))
    summ['R1_partial_STR0.10_Emed_given_dd3'] = {'rho': p, 'lo95': lo, 'hi95': hi, 'pass': bool(lo > 0 or hi < 0)}
    desc = {}
    for a in ['0.05', '0.10', '0.20']:
        c = f'STR_{a}'
        desc[a] = {'rho_STR_dd3_0': spearmanr(d[c], d.dd3_0).statistic, 'rho_STR_Emed': spearmanr(d[c], d.E_med).statistic,
                   'partial_STR_Emed_given_dd3': partial(d[c], d.E_med, d.dd3_0),
                   'partial_STR_Emin_given_dd3_logn': partial(d[c], d.E_min, d.dd3_0, d.log_n_paths),
                   'between_SD': float(d[c].std()), 'mean_replicate_SD': float(d[f'SD_{a}'].mean()),
                   'nonperc_runs': int(d[f'nonperc_{a}'].sum())}
    desc['0.10']['partial_Emin_CI'] = boot(d, lambda z: partial(z['STR_0.10'], z.E_min, z.dd3_0, z.log_n_paths))
    summ['R1_descriptive'] = desc
    summ['check_rho_dd3_0_vs_S3'] = spearmanr(d.dd3_0, d.dd_struct_3D_S3, nan_policy='omit').statistic
    summ['check_rho_dd3_0_vs_Emed'] = spearmanr(d.dd3_0, d.E_med).statistic
    # Risk 2
    m = d.channel_expansion.notna()
    r2 = spearmanr(d.loc[m, 'STR_0.10'], d.loc[m, 'channel_expansion']).statistic
    lo, hi = boot(d[m], lambda z: spearmanr(z['STR_0.10'], z.channel_expansion).statistic)
    summ['R2_rho_STR0.10_channel_expansion'] = {'rho': r2, 'lo95': lo, 'hi95': hi, 'pass': bool(lo > 0 or hi < 0),
                                                'structures': int(m.sum())}
    summ['R2_descriptive_rho_channel_expansion_Emed'] = spearmanr(d.loc[m, 'channel_expansion'], d.loc[m, 'E_med']).statistic
    # Risk 3: supercell-level vs unit-cell-level perturbation on the pilot materials
    sc, _, _ = str_table(runs[runs.set == 'pilot_sc']); sc['name'] = sc.name.str.replace('pilotsc_', '', regex=False)
    uc = pd.read_csv(ROOT/'experiments/str_pilot/pilot_summary.csv')[['name', 'shift_0.10']]
    j = sc[['name', 'STR_0.10']].merge(uc, on='name')
    summ['R3'] = {'materials': len(j), 'spearman_supercell_vs_unitcell': spearmanr(j['STR_0.10'], j['shift_0.10']).statistic,
                  'pass': bool(spearmanr(j['STR_0.10'], j['shift_0.10']).statistic > 0.8),
                  'pairs': j.round(3).values.tolist()}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__':
    main()
