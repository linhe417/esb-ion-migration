"""Round 33: retrospective check of the stage-1 static screen on pool compounds with experimental RT conductivity.
  experiments/sim_venv/bin/python -W ignore -m src.validate33
"""
import json
import numpy as np
import pandas as pd
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from .common import ROOT
from . import screen21_eval as S21
from . import discover33 as D33

OUT = ROOT/'experiments/discover33'


def red(f):
    try: return Composition(f).reduced_formula
    except Exception: return None


def auc(score, y):
    s = pd.Series(score); pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return float((pos.values[:, None] > neg.values[None]).mean() + 0.5*(pos.values[:, None] == neg.values[None]).mean())


def main():
    m = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', low_memory=False)
    rt = m[(m.measurement_temperature_K.between(288, 313) | m.reported_rt.astype(str).str.lower().isin(['true', '1', 'yes'])) & m.log10_sigma_S_cm.notna()].copy()
    rt['red'] = rt.formula_normalized.map(red)
    ex = rt.groupby('red').agg(logsig=('log10_sigma_S_cm', 'median'), n_rec=('log10_sigma_S_cm', 'size'),
                               spg_exp=('space_group_number', lambda x: sorted(set(int(v) for v in x.dropna())) or None))
    d = S21.load(); fin = d.C2_3D.notna(); d['esb_rank'] = np.nan; d.loc[fin, 'esb_rank'] = d.loc[fin, 'C2_3D'].rank(pct=True)
    d['red'] = d.formula.map(red); els = d.formula.str.findall(r'[A-Z][a-z]?').map(set)
    d['selected'] = (d.esb_rank <= D33.TOP) & (d.BVSE_E3D < D33.BVSE_MAX) & (d.hop_3D <= D33.HOP_MAX) & els.map(lambda e: not (e & D33.BAN))
    v = d[d.red.isin(ex.index)].copy()
    v['spg'] = [SpacegroupAnalyzer(Structure.from_file(D33.CIF/f'{x}.cif'), symprec=0.01).get_space_group_number() for x in v.material_id]
    rows = []
    for f, x in v.groupby('red'):
        se = ex.loc[f, 'spg_exp']; y = x[x.spg.isin(se)] if se else x.iloc[:0]; u = y if len(y) else x
        rows.append({'red': f, 'logsig': ex.loc[f, 'logsig'], 'n_rec': int(ex.loc[f, 'n_rec']), 'n_poly': len(x), 'spg_matched': bool(len(y)),
                     'ESB_3D': u.C2_3D.median(), 'BVSE_E3D': u.BVSE_E3D.median(), 'selected': bool(u.selected.mean() >= 0.5),
                     'chem': S21.chem_class(f), 'mids': ','.join(u.material_id)})
    V = pd.DataFrame(rows); V['fast'] = V.logsig >= -4; V.to_csv(OUT/'static_validation.csv', index=False)
    n, nf, ns = len(V), int(V.fast.sum()), int(V.selected.sum()); tp = int((V.fast & V.selected).sum())
    k = V.sort_values('BVSE_E3D').head(ns)
    sp = lambda a: float(pd.Series(a).rank().corr(V.logsig.rank()))
    out = {'n_formulas': n, 'n_fast (σ≥1e-4)': nf, 'base rate': nf/n, 'n_selected': ns, 'true positives': tp,
           'precision': tp/ns if ns else np.nan, 'recall': tp/nf if nf else np.nan,
           'precision of BVSE-only top-k (same k)': float(k.fast.mean()) if ns else np.nan,
           'AUC -ESB_3D (percolating only)': auc(-V.ESB_3D[V.ESB_3D.notna()], V.fast[V.ESB_3D.notna()]),
           'AUC -BVSE': auc(-V.BVSE_E3D[V.BVSE_E3D.notna()], V.fast[V.BVSE_E3D.notna()]),
           'Spearman -ESB_3D vs logsig': sp(-V.ESB_3D), 'Spearman -BVSE vs logsig': sp(-V.BVSE_E3D),
           'n non-percolating ESB': int(V.ESB_3D.isna().sum())}
    (OUT/'static_validation_summary.json').write_text(json.dumps(out, indent=1, default=float))
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print(json.dumps(out, indent=1, default=float))
    print('\nfast conductors (σ ≥ 1e-4) and whether the screen selected them:')
    print(V[V.fast].sort_values('logsig', ascending=False)[['red', 'logsig', 'chem', 'ESB_3D', 'BVSE_E3D', 'selected', 'spg_matched']].round(3).to_string(index=False))
    print('\nselected by the screen:')
    print(V[V.selected].sort_values('logsig', ascending=False)[['red', 'logsig', 'chem', 'ESB_3D', 'BVSE_E3D', 'fast']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
