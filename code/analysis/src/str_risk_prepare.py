"""STR risk check, step 1: write pristine Li supercells (round-11 reconstruction) as CIF for dd_fast.

Run: experiments/feature_venv/bin/python -W ignore -m src.str_risk_prepare
"""
import ase.io
import pandas as pd

from .common import ROOT
from .uma_neb_round11 import reconstruct

OUT = ROOT/'experiments/str_risk'


def main():
    (OUT/'pristine_cif').mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(ROOT/'experiments/uma_neb/path_barriers.csv', dtype={'icsd': str})
    s1 = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S1_Li.csv'); s1['icsd'] = s1.ICSD.astype(str)
    first = P.groupby('icsd').path.min()
    names = []
    for ic in sorted(s1.icsd.unique()):
        a, _, _ = reconstruct(ic, int(first[ic]))
        ase.io.write(OUT/'pristine_cif'/f'{ic}.cif', a, format='cif')
        names.append(ic)
    pd.Series(names).to_json(OUT/'neb_names.json', orient='values')
    print(len(names), 'pristine CIFs written')


if __name__ == '__main__':
    main()
