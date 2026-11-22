"""Round 21 screening analysis (pre-registered: experiments/screen21/protocol.md).
  experiments/feature_venv/bin/python -W ignore -m src.screen21_eval targets   # after the ESB batch: writes dd_targets.json
  experiments/feature_venv/bin/python -W ignore -m src.screen21_eval final     # after the Δd batch: candidate list
"""
import csv
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import ROOT

OUT = ROOT/'experiments/screen21'
CUT_DD = 0.65
KNOWN = {'Li10GeP2S12': 'LGPS', 'Li7La3Zr2O12': 'LLZO', 'Li3PS4': 'Li3PS4', 'Li6PS5Cl': 'argyrodite Li6PS5Cl', 'Li3YCl6': 'Li3YCl6',
         'Li3InCl6': 'Li3InCl6', 'LiTi2(PO4)3': 'LTP', 'Li3N': 'Li3N', 'Li7P3S11': 'Li7P3S11', 'Li4GeS4': 'Li4GeS4', 'Li3PO4': 'Li3PO4'}


def chem_class(formula):
    import re
    if not isinstance(formula, str): return None
    e = set(re.findall(r'[A-Z][a-z]?', formula))
    if 'O' in e and e & {'S', 'Se', 'Te'}: return 'mixed'
    if 'O' in e: return 'oxide'
    if e & {'S', 'Se', 'Te'}: return 'sulfide'
    if e & {'F', 'Cl', 'Br', 'I'}: return 'halide'
    if 'N' in e: return 'nitride'
    return 'other'


def load():
    pool = pd.read_csv(OUT/'pool.csv')
    E = pd.DataFrame([json.loads(p.read_text()) for p in (OUT/'esb').glob('*.json')])
    d = pool.merge(E, on='material_id', how='left')
    z = zipfile.ZipFile(ROOT/'data/external/litraj/BVEL13k.zip')
    bv = pd.DataFrame(list(csv.DictReader(io.StringIO(z.read('BVEL13k/BVEL13k_index.csv').decode()))))
    for c in ['E_1D', 'E_2D', 'E_3D']: bv[c] = pd.to_numeric(bv[c], errors='coerce')
    d = d.merge(bv[['material_id', 'E_3D']].rename(columns={'E_3D': 'BVSE_E3D'}), on='material_id', how='left')
    t = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    dft = t.groupby('material_id').agg(dft_min_Em=('em_dft', 'min'), dft_hops=('em_dft', 'size'))
    return d.merge(dft, left_on='material_id', right_index=True, how='left')


def main():
    stage = sys.argv[1]
    d = load()
    ok = d[d.get('error', pd.Series(index=d.index, dtype=object)).isna() & d.C2_3D.notna()] if 'error' in d else d[d.C2_3D.notna()]
    if stage == 'targets':
        ok = ok.assign(esb_rank=ok.C2_3D.rank(pct=True))
        tg = ok[ok.esb_rank <= 0.20].material_id.tolist()
        (OUT/'dd_targets.json').write_text(json.dumps(tg))
        print(f'pool {len(d)} | ESB computed {len(ok)} | non-percolating within 7 Å {int(d.C2_3D.isna().sum())} | Δd targets (ESB top 20%) {len(tg)}')
        print('ESB_3D vs BVSE E_3D (pool, Spearman):', round(spearmanr(ok.C2_3D, ok.BVSE_E3D, nan_policy='omit').statistic, 3))
        return
    D = pd.DataFrame([json.loads(p.read_text()) for p in (OUT/'dd').glob('*.json')])
    if 'error' not in D: D['error'] = np.nan
    D['dd_status'] = np.where(D.error.notna(), 'error', np.where(D.dd_3D.notna(), 'finite', 'non-percolating'))
    d = d.merge(D[['material_id', 'dd_3D', 'dd_status']], on='material_id', how='left')
    d['esb_rank'] = d.C2_3D.rank(pct=True)
    d['chem'] = d.formula.map(chem_class)
    top10 = d[d.esb_rank <= 0.10].copy()
    missed = top10[(top10.dd_status == 'finite') & (top10.dd_3D > CUT_DD)]          # pre-registered definition
    nonperc = top10[top10.dd_status == 'non-percolating']                            # also rejected by the Δd rule; reported separately
    both = top10[(top10.dd_status == 'finite') & (top10.dd_3D <= CUT_DD)]
    rest = d[d.esb_rank > 0.10]

    def wilson(k, n, z=1.96):
        if n == 0: return (np.nan, np.nan)
        p = k/n; c = (p + z*z/(2*n))/(1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n); return (c - h, c + h)

    def s(x, nm):
        b = x.BVSE_E3D.dropna(); k = int((b < 0.5).sum()); lo, hi = wilson(k, len(b))
        return {'group': nm, 'n': len(x), 'BVSE_E3D_median': float(b.median()), 'BVSE_E3D<0.5_share': k/len(b) if len(b) else np.nan,
                'share_lo95': lo, 'share_hi95': hi, 'with_DFT': int(x.dft_min_Em.notna().sum()),
                'DFT_min_Em_median': float(x.dft_min_Em.median()) if x.dft_min_Em.notna().any() else None}
    summ = [s(missed, 'Δd-missed (pre-registered: ESB top 10%, finite Δd_3D > 0.65 Å)'),
            s(nonperc, 'ESB top 10%, Δd_3D non-percolating'), s(both, 'selected by both (ESB top 10%, Δd_3D ≤ 0.65 Å)'),
            s(rest, 'rest of pool (ESB rank > 10% or non-percolating)'), s(d, 'whole pool')]
    S = pd.DataFrame(summ); S.to_csv(OUT/'group_summary.csv', index=False)
    print('Δd status within ESB top 10%:', top10.dd_status.value_counts(dropna=False).to_dict())
    print('Chemistry, Δd-missed:', missed.chem.value_counts().to_dict(), '| selected by both:', both.chem.value_counts().to_dict())
    cols = ['material_id', 'formula', 'chem', 'n_atoms', 'n_Li', 'C2_3D', 'esb_rank', 'dd_3D', 'BVSE_E3D', 'dft_min_Em', 'dft_hops']
    missed.sort_values('C2_3D')[cols].to_csv(OUT/'candidates_dd_missed.csv', index=False)
    nonperc.sort_values('C2_3D')[cols].to_csv(OUT/'candidates_dd_nonpercolating.csv', index=False)
    both.sort_values('C2_3D')[cols].to_csv(OUT/'selected_by_both.csv', index=False)
    from .common import composition_key
    known_keys = {composition_key(f): nm for f, nm in KNOWN.items()}
    d['ck'] = d.formula.map(lambda f: composition_key(f) if isinstance(f, str) else None)
    kn = d[d.ck.isin(known_keys)].assign(known=lambda x: x.ck.map(known_keys))[['known', 'material_id', 'C2_3D', 'esb_rank', 'dd_3D', 'dd_status', 'BVSE_E3D']]
    kn.to_csv(OUT/'known_conductors_check.csv', index=False)
    pd.set_option('display.width', 220)
    print(S.round(3).to_string(index=False))
    print('\nKnown conductors present in the pool:'); print(kn.sort_values('esb_rank').round(3).to_string(index=False))
    print('\nTop Δd-missed candidates (lowest ESB_3D):'); print(missed.sort_values('C2_3D')[cols].head(25).round(3).to_string(index=False))
    print('\nESB top 10% with Δd non-percolating:'); print(nonperc.sort_values('C2_3D')[cols].head(15).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
