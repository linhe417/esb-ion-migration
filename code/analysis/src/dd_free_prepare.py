"""Round 14b step 1: pristine supercells for all 382 UMA-NEB structures (any mobile ion) as CIF.
Run: experiments/feature_venv/bin/python -W ignore -m src.dd_free_prepare
"""
import json, zipfile
import ase.io
import numpy as np
import pandas as pd
from ase import Atoms
from .common import ROOT
from .uma_neb_inventory import read_poscar

OUT = ROOT/'experiments/dd_free14'
ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'


def main():
    (OUT/'pristine_cif').mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(ROOT/'experiments/transfer_desc/paths.csv', dtype={'icsd': str})
    P = P[P.get('error', pd.Series(index=P.index)).isna()]
    z = zipfile.ZipFile(ZIP); jobs = {}
    for ic, g in P.groupby('icsd'):
        r = g.sort_values('path').iloc[0]; ion = r.ion; path = int(r.path)
        lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{ic}_{path}_0_relax').decode())
        f6 = read_poscar(z.read(f'S1_data/{ic}_{path}_6_relax').decode())[1]
        cand = [i for i, s in enumerate(sp) if s == ion]
        df = f6 - f0; df -= np.round(df); disp = np.linalg.norm(df @ lat, axis=1)
        k = cand[int(np.argmax(disp[cand]))]
        a = Atoms(symbols=list(sp) + [ion], scaled_positions=np.vstack([f0, f6[k]]) % 1.0, cell=lat, pbc=True)
        ase.io.write(OUT/'pristine_cif'/f'{ic}.cif', a, format='cif'); jobs[ic] = ion
    (OUT/'jobs.json').write_text(json.dumps(jobs)); print(len(jobs), 'structures', pd.Series(jobs).value_counts().to_dict())


if __name__ == '__main__':
    main()
