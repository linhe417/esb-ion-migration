"""Summarise the STR feasibility pilot (descriptive only; no conductivity labels are read).

Run: experiments/feature_venv/bin/python -W ignore -m src.str_pilot_summary
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import ROOT

OUT = ROOT/'experiments/str_pilot'


def main():
    recs = [json.loads(p.read_text()) for p in sorted((OUT/'json').glob('*.json'))]
    rows = []
    for r in recs:
        dp = {int(k): v for k, v in (r.get('dim_path') or {}).items()}
        rows.append({'name': r['name'], 'amp': r['amp'], 'rep': r['rep'], 'status': r['status'],
                     'dd3': dp.get(3, np.nan), 'dd2': dp.get(2, np.nan), 'dd1': dp.get(1, np.nan),
                     'paths': r.get('n_unique_paths'), 'seconds': r['seconds'], 'path_dd': r.get('path_dd')})
    d = pd.DataFrame(rows)
    base = d[d.amp == 0].set_index('name')
    out = []
    for n, g in d[d.amp > 0].groupby('name'):
        b = base.loc[n]
        pdd = np.array(b.path_dd, dtype=float)
        row = {'name': n, 'dd3_0': b.dd3, 'paths_0': b.paths, 'seconds_0': b.seconds,
               'near_critical_paths_0.05': int(np.sum(np.abs(pdd - b.dd3) <= 0.05)) if np.isfinite(b.dd3) else np.nan}
        for a, q in g.groupby('amp'):
            row[f'shift_{a:.2f}'] = float(np.nanmean(q.dd3) - b.dd3)
            row[f'sd_{a:.2f}'] = float(np.nanstd(q.dd3))
            row[f'nonperc_{a:.2f}'] = int(q.dd3.isna().sum())
            row[f'seconds_{a:.2f}'] = float(q.seconds.mean())
        out.append(row)
    S = pd.DataFrame(out); S.to_csv(OUT/'pilot_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(S.round(3).to_string(index=False))
    print('errors:', d[d.status != 'ok'][['name', 'amp', 'rep']].values.tolist())
    for a in ['0.05', '0.10', '0.20']:
        c = S[[f'shift_{a}', 'dd3_0', 'near_critical_paths_0.05']].dropna()
        if len(c) >= 5:
            print(f'amp {a}: rho(shift, dd3_0)={spearmanr(c[f"shift_{a}"], c.dd3_0).statistic:.2f}  '
                  f'rho(shift, near_critical)={spearmanr(c[f"shift_{a}"], c["near_critical_paths_0.05"]).statistic:.2f}  '
                  f'between-material SD of shift={c[f"shift_{a}"].std():.3f}  mean within-material SD={S[f"sd_{a}"].mean():.3f}')


if __name__ == '__main__':
    main()
