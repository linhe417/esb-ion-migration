"""Inventory of the Saravanan & Mo (Adv. Mater. 2026) UMA-NEB dataset and its overlap with this project.

Data: figshare 10.6084/m9.figshare.32221506 (CC BY 4.0), downloaded 2026-11-12 to data/external/uma_neb_figshare/
(UMA_NEB_energy.csv md5 7872731c57370a28cf158dac50fc9966, umaneb_data.zip md5 e8645198263ca822ba280dc1fd215ec1).
Names are <ICSD>_<path>_<image>_relax, 7 CI-NEB images per path; files are POSCAR text read straight from the zip.

Run: experiments/feature_venv/bin/python -W ignore -m src.uma_neb_inventory
Output: experiments/uma_neb/{path_barriers.csv, structures.csv, overlap_records.csv, summary.json}
Only reads; the downloaded files and the archives are not modified.
"""
import io
import json
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd

from .common import ROOT

SRC = ROOT/'data/external/uma_neb_figshare'
OUT = ROOT/'experiments/uma_neb'


def read_poscar(text):
    ln = text.splitlines()
    scale = float(ln[1].split()[0])
    lat = np.array([[float(x) for x in ln[i].split()[:3]] for i in (2, 3, 4)])*scale
    species, counts = ln[5].split(), [int(x) for x in ln[6].split()]
    cart = ln[7].strip().lower().startswith(('c', 'k'))
    n = sum(counts)
    xyz = np.array([[float(x) for x in ln[8+i].split()[:3]] for i in range(n)])
    frac = np.linalg.solve(lat.T, (xyz*scale if cart else xyz).T).T if cart else xyz
    sp = [s for s, c in zip(species, counts) for _ in range(c)]
    return lat, frac, sp, dict(zip(species, counts))


def paths():
    e = pd.read_csv(SRC/'UMA_NEB_energy.csv')
    p = e.St_list.str.extract(r'^(\d+)_(\d+)_(\d+)_relax$')
    e['icsd'], e['path'], e['img'] = p[0], p[1].astype(int), p[2].astype(int)
    z = zipfile.ZipFile(SRC/'umaneb_data.zip')
    rows = []
    for (icsd, path), g in e.groupby(['icsd', 'path'], sort=False):
        E = g.sort_values('img')['UMA-energy'].to_numpy()
        lat, f0, sp, cnt = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
        _, f6, sp6, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_{len(E)-1}_relax').decode())
        assert sp == sp6
        df = f6 - f0; df -= np.round(df)
        disp = np.linalg.norm(df @ lat, axis=1)
        k = int(np.argmax(disp))
        rows.append({'icsd': icsd, 'path': path, 'ion': sp[k], 'hop_A': disp[k],
                     'second_largest_disp_A': np.sort(disp)[-2],
                     'E_kra_eV': E.max() - (E[0]+E[-1])/2, 'E_forward_eV': E.max() - E[0],
                     'dE_end_eV': E[-1] - E[0], 'ts_image': int(np.argmax(E)),
                     'supercell_counts': json.dumps(cnt)})
    return pd.DataFrame(rows)


def reduced(cnt, ion):
    c = dict(cnt); c[ion] = c.get(ion, 0) + 1          # single-vacancy supercell -> pristine
    g = np.gcd.reduce(list(c.values()))
    return ''.join(f'{el}{v//g if v//g != 1 else ""}' for el, v in sorted(c.items()))


def icsd_norm(s):
    s = pd.Series(s, dtype='object')
    return s.map(lambda x: str(int(float(x))) if isinstance(x, (str, float, int)) and re.fullmatch(r'\d+(\.0+)?', str(x)) else None)


def experimental_tables():
    """Experimental labels that carry an ICSD collection code."""
    out = []
    m = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', low_memory=False, dtype={'icsd_id': str})
    m['icsd'] = icsd_norm(m.icsd_id)
    m = m[m.icsd.notna()]
    for _, r in m.iterrows():
        out.append({'icsd': r.icsd, 'source': r.dataset, 'formula': r.formula_raw, 'doi': r.doi_normalized,
                    'log_sigma': r.log10_sigma_S_cm, 'sigma_rt_clean': bool(r.eligible_reported_rt_candidate),
                    'Ea_eV': r.activation_energy_eV,
                    'note': 'unverified secondary transcription' if r.dataset == 'laskowski' else ''})
    z = zipfile.ZipFile(ROOT/'archive/data_raw.zip')              # USMNet release (Ea column), read-only
    u = pd.concat([pd.read_csv(io.BytesIO(z.read(f'data/raw/usmnet_2026/{s}.csv'))).assign(split=s)
                   for s in ['train', 'val', 'test']], ignore_index=True)
    u['icsd'] = icsd_norm(u['structure files'].astype(str).str.replace(r'\.cif$', '', regex=True))
    for _, r in u[u.icsd.notna()].iterrows():
        out.append({'icsd': r.icsd, 'source': 'usmnet_release', 'formula': r.composition, 'doi': r.get('Link to reference'),
                    'log_sigma': r.get('log_target'), 'sigma_rt_clean': np.nan,
                    'Ea_eV': pd.to_numeric(r.get('Arrhenius Barrier (eV)'), errors='coerce'), 'note': r.split})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = paths()
    P.to_csv(OUT/'path_barriers.csv', index=False)
    S = (P.groupby('icsd').agg(ion=('ion', lambda s: Counter(s).most_common(1)[0][0]),
                               ions_seen=('ion', lambda s: ','.join(sorted(set(s)))),
                               n_paths=('path', 'size'), E_kra_min=('E_kra_eV', 'min'),
                               E_kra_median=('E_kra_eV', 'median'), E_kra_max=('E_kra_eV', 'max'),
                               counts=('supercell_counts', 'first')).reset_index())
    S['formula'] = [reduced(json.loads(c), i) for c, i in zip(S.counts, S.ion)]
    X = experimental_tables()
    L = X.merge(S[['icsd', 'ion', 'formula', 'n_paths', 'E_kra_min', 'E_kra_median']], on='icsd',
                suffixes=('_exp', '_neb'))
    L.to_csv(OUT/'overlap_records.csv', index=False)
    S.drop(columns='counts').to_csv(OUT/'structures.csv', index=False)
    li = S[S.ion == 'Li']
    summ = {
        'paths': len(P), 'structures': len(S),
        'structures_by_ion': S.ion.value_counts().to_dict(), 'paths_by_ion': P.ion.value_counts().to_dict(),
        'structures_with_mixed_ion_labels': int((S.ions_seen.str.contains(',')).sum()),
        'Li_E_kra_eV_quantiles': li.E_kra_min.quantile([0, .25, .5, .75, 1]).round(3).to_dict(),
        'Li_paths_E_kra_quantiles': P[P.ion == 'Li'].E_kra_eV.quantile([0, .25, .5, .75, 1]).round(3).to_dict(),
        'Li_structures_overlap': {
            src: {'icsd_matched': int(g.icsd.nunique()),
                  'with_Ea': int(g[g.Ea_eV.notna()].icsd.nunique()),
                  'with_rt_sigma_clean': int(g[g.sigma_rt_clean == True].icsd.nunique())}
            for src, g in L[L.ion == 'Li'].groupby('source')},
        'Li_structures_any_Ea': int(L[(L.ion == 'Li') & L.Ea_eV.notna()].icsd.nunique()),
        'Li_structures_any_Ea_excluding_laskowski': int(L[(L.ion == 'Li') & L.Ea_eV.notna()
                                                          & (L.source != 'laskowski')].icsd.nunique()),
        'Li_structures_any_sigma': int(L[(L.ion == 'Li') & L.log_sigma.notna()].icsd.nunique()),
    }
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()
