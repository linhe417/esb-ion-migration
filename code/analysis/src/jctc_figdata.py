"""Per-hop table for the added JCTC figures (parity and error analysis). Descriptive only; no new test.
  python -W ignore -m src.jctc_figdata     ->  experiments/jctc_figs/barriers.csv
Columns: set, id, ion, y (NEB barrier, eV), ESB (v1.0, e^2/4pi eps0 A), dd (the Delta d baseline of the set), anion, hop_A.
"""
import pandas as pd

from .common import ROOT
from . import bvsepath52 as B52
from . import components25 as C25

OUT = ROOT/'experiments/jctc_figs'


def main():
    S = B52.load(); rows = []
    uma_f = pd.read_csv(ROOT/'experiments/uma_neb/structures.csv', dtype={'icsd': str}).drop_duplicates('icsd').set_index('icsd').formula
    for nm, s in S.items():
        t = s['t'].copy()
        if nm == 'UMA-final':
            dd = t.dd_lin; an = t.icsd.map(uma_f).map(C25.chem); hop = t.hop_A; ids = t.id
        elif nm == 'Lit':
            dd = t.dd_author; an = t.pristine_formula.map(C25.chem); hop = t.hop_A; ids = t.id
        else:
            dd = t.dd_NEB; an = t.chem.replace({'mixed': 'mixed O/S'}); hop = t.hop_A; ids = t.edge_id
        rows.append(pd.DataFrame(dict(set=nm, id=ids.astype(str), ion=s['ion'], y=s['y'], ESB=t.ESB.to_numpy(float), dd=dd.to_numpy(float),
                                      anion=an.to_numpy(), hop_A=hop.to_numpy(float))))
    d = pd.concat(rows, ignore_index=True); OUT.mkdir(parents=True, exist_ok=True); d.to_csv(OUT/'barriers.csv', index=False)
    print(d.groupby(['set', 'anion']).size())


if __name__ == '__main__':
    main()
