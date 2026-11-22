"""Round 42: 'underestimated' fast conductors = ESB (and BVSE) predict fast bulk, literature measured slow.
Pre-registered: experiments/underest42/protocol.md. Hypothesis generation only (labels were seen in earlier rounds).
  experiments/dd_venv/bin/python -I -W ignore src/underest42.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import theilslopes

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'experiments/underest42'
REDOX = {'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Mo', 'Ru'}


def main():
    from pymatgen.core import Composition
    M = pd.DataFrame(json.loads((ROOT/'experiments/usm_md34/manifest.json').read_text()))
    bv = json.loads((ROOT/'experiments/usm_md34/bvse_formal.json').read_text())
    M['BVSE'] = pd.to_numeric(pd.Series([bv.get(m, {}).get('E_3D') for m in M.mid]), errors='coerce')
    A = pd.read_csv(ROOT/'experiments/audit_lili.csv')[['mid', 'min_LiLi']]; M = M.merge(A, on='mid', how='left')
    C = pd.read_csv(ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv'); C['name'] = C['name'].astype(str)
    C = C[['name', 'Arrhenius Barrier (eV)', 'doi_normalized', 'composition_key']].rename(columns={'Arrhenius Barrier (eV)': 'Ea_exp'})
    M = M.merge(C.drop_duplicates('name'), on='name', how='left')
    M['ESB_3D'] = pd.to_numeric(M.ESB_3D, errors='coerce')
    M['redox'] = [bool(REDOX & {e.symbol for e in Composition(c).elements}) for c in M.composition]
    ex = {'E1 ESB missing/non-percolating': ~np.isfinite(M.ESB_3D), 'E2 BVSE missing': M.BVSE.isna(),
          'E3 min Li-Li < 2.0 A': M.min_LiLi < 2.0, 'E4 redox TM': M.redox}
    keep = np.ones(len(M), bool); cnt = {}
    for k, m in ex.items(): cnt[k] = int((m & keep).sum()); keep &= ~m.to_numpy()
    P = M[keep].copy().reset_index(drop=True)
    fit = {}
    for col, tag in (('ESB_3D', 'ESB'), ('BVSE', 'BVSE')):
        s, i, lo, hi = theilslopes(P.logsig, P[col]); fit[tag] = {'slope': float(s), 'intercept': float(i), 'slope 95%': [float(lo), float(hi)]}
        P[f'yhat_{tag}'] = i + s*P[col]; P[f'r_{tag}'] = P.logsig - P[f'yhat_{tag}']
    P['r_mean'] = (P.r_ESB + P.r_BVSE)/2
    main_ = P[(P.yhat_ESB >= -5) & (P.r_ESB <= -1.5) & (P.r_BVSE <= -1.5)].sort_values('r_mean')
    n_main = len(main_); fill = pd.DataFrame()
    if n_main < 5:
        fill = P[(P.yhat_ESB >= -5) & (P.r_ESB < 0) & (P.r_BVSE < 0) & ~P.mid.isin(main_.mid)].sort_values('r_mean').head(5 - n_main)
    L = pd.concat([main_.head(20).assign(list='main'), fill.assign(list='fill')])
    sec = P[(P.yhat_ESB >= -5) & (P.r_ESB <= -1.5)].sort_values('r_ESB')
    # other measurements of the same composition in the unified 4-source database (different DOI, RT, '=')
    U = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', low_memory=False)
    U = U[(U.sigma_relation == '=') & U.log10_sigma_S_cm.notna() & U.measurement_temperature_K.between(288, 313)]
    def others(r):
        u = U[(U.composition_key == r.composition_key) & (U.doi_normalized != r.doi_normalized)]
        return pd.Series({'n_other_doi': u.doi_normalized.nunique(), 'max_other_logsig': u.log10_sigma_S_cm.max() if len(u) else np.nan,
                          'other_dois': '; '.join(sorted(set(u.doi_normalized.dropna().astype(str))))[:300]})
    for D in (L, sec):
        if len(D): D[['n_other_doi', 'max_other_logsig', 'other_dois']] = D.apply(others, axis=1)
    cols = ['list', 'mid', 'name', 'composition', 'chem', 'group', 'logsig', 'yhat_ESB', 'r_ESB', 'yhat_BVSE', 'r_BVSE', 'r_mean', 'ESB_3D', 'BVSE',
            'Ea_exp', 'min_LiLi', 'doi_normalized', 'n_other_doi', 'max_other_logsig', 'other_dois']
    OUT.mkdir(parents=True, exist_ok=True); L[cols].to_csv(OUT/'candidates.csv', index=False)
    sec[[c for c in cols if c != 'list']].to_csv(OUT/'secondary_esb_only.csv', index=False); P.to_csv(OUT/'pool.csv', index=False)
    out = {'n records': len(M), 'excluded (sequential)': cnt, 'n pool': len(P), 'fits (logsig ~ x)': fit,
           'residual SD': {'ESB': float(P.r_ESB.std()), 'BVSE': float(P.r_BVSE.std())},
           'n main list (before cap)': n_main, 'n fill': len(fill), 'n secondary (ESB only)': len(sec)}
    (OUT/'summary.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    pd.set_option('display.width', 250)
    print(L[cols[:17]].round(2).to_string(index=False)); print('\nsecondary (ESB only):'); print(sec[cols[1:13]].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
