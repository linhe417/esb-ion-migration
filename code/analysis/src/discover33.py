"""Round 33 (pre-registered: experiments/discover33/protocol.md): predict new fast Li-ion conductors.
Stage 1 = consensus shortlist (ESB_3D v1.0 + BVSE) with novelty grading; no MLIP, no downloads.
  experiments/sim_venv/bin/python -W ignore -m src.discover33 stage1
"""
import re
import sys

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Structure

from .common import ROOT
from . import screen21_eval as S21

OUT = ROOT/'experiments/discover33'
CIF = ROOT/'experiments/screen21/cif'
TOP, BVSE_MAX, HOP_MAX, LILI_MIN, ANY_MIN = 0.15, 0.5, 5.0, 2.2, 1.0
BAN = {'Tl', 'Hg', 'Cd', 'As', 'Be', 'Pb', 'U', 'Th', 'Np', 'Pu', 'Tc', 'Pm', 'Ac', 'Ra', 'Po', 'He', 'Ne', 'Ar', 'Kr', 'Xe', 'Rn'}


def red(f):
    try: return Composition(f).reduced_formula
    except Exception: return None


def chemsys(f):
    try: return '-'.join(sorted(e.symbol for e in Composition(f).elements))
    except Exception: return None


def geometry(mid):
    s = Structure.from_file(CIF/f'{mid}.cif'); D = s.distance_matrix + np.eye(len(s))*99
    li = np.array([sp.symbol == 'Li' for sp in s.species])
    return float(D[np.ix_(li, li)].min()) if li.sum() > 1 else np.nan, float(D.min())


def novelty_tables():
    m = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', usecols=['formula_normalized', 'dataset', 'log10_sigma_S_cm'], low_memory=False)
    m['red'] = m.formula_normalized.map(red); m['cs'] = m.formula_normalized.map(chemsys)
    k = pd.read_csv(ROOT/'experiments/kahle_c2/structures.csv'); k['red'] = k.formula.map(red)
    exp_red = m.groupby('red').agg(exp_n=('dataset', 'size'), exp_logsig_max=('log10_sigma_S_cm', 'max'))
    return exp_red, set(m.cs.dropna()), set(k.red.dropna())


def stage1():
    OUT.mkdir(parents=True, exist_ok=True)
    d = S21.load(); d = d[d.C2_3D.notna()].copy()
    d['esb_rank'] = d.C2_3D.rank(pct=True); d['chem'] = d.formula.map(S21.chem_class)
    d['red'] = d.formula.map(red); d['cs'] = d.formula.map(chemsys)
    exp_red, exp_cs, kahle = novelty_tables()
    d = d.merge(exp_red, left_on='red', right_index=True, how='left')
    d['in_kahle_aimd'] = d.red.isin(kahle)
    d['novelty'] = np.where(d.exp_n.notna() | d.in_kahle_aimd, 'known', np.where(d.cs.isin(exp_cs), 'related system known', 'not reported (local DBs)'))
    els = d.formula.map(lambda f: set(re.findall(r'[A-Z][a-z]?', f)))
    d['banned_el'] = els.map(lambda e: ','.join(sorted(e & BAN)))
    c1 = d.esb_rank <= TOP; c2 = d.BVSE_E3D < BVSE_MAX; c3 = d.hop_3D <= HOP_MAX; c4 = d.banned_el == ''
    pre = d[c1 & c2 & c3 & c4].copy()
    g = pre.material_id.map(geometry); pre['min_LiLi'] = [x[0] for x in g]; pre['min_any'] = [x[1] for x in g]
    pre['c5_geometry_ok'] = (pre.min_LiLi >= LILI_MIN) & (pre.min_any >= ANY_MIN)
    funnel = {'pool (ESB_3D finite)': len(d), 'C1 ESB top 15%': int(c1.sum()), '+C2 BVSE < 0.5 eV': int((c1 & c2).sum()),
              '+C3 hop ≤ 5 Å': int((c1 & c2 & c3).sum()), '+C4 no toxic/radioactive': len(pre), '+C5 geometry ok': int(pre.c5_geometry_ok.sum())}
    sl = pre[pre.c5_geometry_ok]
    cols = ['material_id', 'formula', 'red', 'chem', 'n_atoms', 'n_Li', 'C2_3D', 'esb_rank', 'Ec_3D', 'hop_3D', 'BVSE_E3D', 'dft_min_Em', 'dft_hops',
            'min_LiLi', 'novelty', 'exp_n', 'exp_logsig_max', 'in_kahle_aimd']
    sl = sl.sort_values('C2_3D')[cols]; sl.to_csv(OUT/'shortlist_all.csv', index=False)
    new = sl[sl.novelty != 'known']; new.to_csv(OUT/'shortlist_new.csv', index=False)
    ctrl = sl[sl.novelty == 'known']; ctrl.to_csv(OUT/'known_in_shortlist.csv', index=False)
    rej = pre[~pre.c5_geometry_ok][['material_id', 'formula', 'C2_3D', 'BVSE_E3D', 'min_LiLi', 'min_any']]; rej.to_csv(OUT/'rejected_geometry.csv', index=False)
    # where do the round-21 known conductors fall under the same rules?
    kn = pd.read_csv(ROOT/'experiments/screen21/known_conductors_check.csv')[['known', 'material_id']]
    kn = kn.merge(d[['material_id', 'C2_3D', 'esb_rank', 'BVSE_E3D', 'hop_3D']], on='material_id', how='left')
    kn['passes_C1_C3'] = (kn.esb_rank <= TOP) & (kn.BVSE_E3D < BVSE_MAX) & (kn.hop_3D <= HOP_MAX); kn.to_csv(OUT/'known_conductors_rules.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print('funnel', funnel); print('novelty counts in shortlist', sl.novelty.value_counts().to_dict())
    print('\nknown conductors under the same rules:'); print(kn.round(3).to_string(index=False))
    print('\nshortlist (not "known"):'); print(new.drop(columns=['red']).round(3).to_string(index=False))
    print('\nknown compounds that passed (controls):'); print(ctrl[['material_id', 'formula', 'C2_3D', 'BVSE_E3D', 'exp_logsig_max', 'in_kahle_aimd']].round(3).to_string(index=False))
    print('\nrejected by geometry:'); print(rej.round(3).to_string(index=False))


if __name__ == '__main__':
    {'stage1': stage1}[sys.argv[1]]()
