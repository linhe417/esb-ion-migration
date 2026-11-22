"""Round 52 implementation check (no labels): src/bvse_point.energy must reproduce BVlain 0.25.1 bvse_distribution.
  experiments/bvse_venv/bin/python -I src/bvsepath52_check.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import bvse_point as BP  # noqa: E402
from bvlain import Lain  # noqa: E402

UMA_ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
OXI = json.loads((ROOT/'experiments/coulomb14/oxidation.json').read_text())
CASES = [('18004', 'Li'), (None, 'Na'), (None, 'Mg')]


def pick(z, ion):
    import pandas as pd
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    r = d[(d.ion == ion) & (d.split == 'final')].sort_values('icsd').iloc[0]
    return r.icsd, int(r.path)


def main():
    z = zipfile.ZipFile(UMA_ZIP); rng = np.random.default_rng(0); worst = 0.0
    import pandas as pd
    d = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv', dtype={'icsd': str})
    for icsd, ion in CASES:
        if icsd is None: icsd, path = pick(z, ion)
        else: path = int(d[(d.icsd == icsd)].path.iloc[0])
        at = read(io.StringIO(z.read(f'S1_data/{icsd}_{path}_0_relax').decode()), format='vasp')
        ox = OXI[icsd]; at.set_array('oxi_states', np.array([float(ox.get(s, 0.0)) for s in at.get_chemical_symbols()]))
        calc = Lain(verbose=False); calc.read_atoms(at, oxi_check=False)
        calc.bvse_distribution(mobile_ion=f'{ion}{BP.Q_MOB[ion]}+', r_cut=10, resolution=0.2, k=100)
        sites, ref = calc.sites, calc.distribution
        sel = rng.choice(len(sites), size=min(300, len(sites)), replace=False)
        fw = calc.supercell; el = np.array(fw.get_chemical_symbols()); q = fw.get_array('oxi_states')
        ap = BP.atom_params(ion, el, q)
        mine = BP.energy(sites[sel], fw.positions, ap, ion)
        err = float(np.max(np.abs(mine - ref[sel]))); worst = max(worst, err)
        print(icsd, path, ion, 'framework atoms', len(fw), 'max |diff| eV', f'{err:.2e}', 'E range', f'{ref[sel].min():.2f}..{ref[sel].max():.2f}')
    print('PASS' if worst < 1e-6 else 'FAIL', worst)


if __name__ == '__main__':
    main()
