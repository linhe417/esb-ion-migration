"""Round 10: write CIFs for the Δd run from the repaired integer structures (our code; ase + pymatgen only).

Run: experiments/dd_venv/bin/python -I src/dd_prepare_structures.py
Cohort = round-7 clean cohort restricted to physical_integer_v1 status unchanged/repaired (protocol.md).
"""
import csv, json, os, sys
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COHORT = os.path.join(ROOT, 'experiments/paper_factors_round7_clean/cohort_features.csv')
MANI = os.path.join(ROOT, 'data/processed/physical_integer_v1/manifest.json')
SDIR = os.path.join(ROOT, 'data/processed/physical_integer_v1/structures')
OUT = os.path.join(ROOT, 'experiments/dd_round10/cif'); os.makedirs(OUT, exist_ok=True)
SEEDS = (17, 42, 2026)

status = {r['name']: r['status'] for r in json.load(open(MANI))['records']}
rows = list(csv.DictReader(open(COHORT, newline='')))
keep = [r for r in rows if status.get(r['name']) in ('unchanged', 'repaired')]
jobs, missing = [], []
for r in keep:
    for s in SEEDS:
        src = os.path.join(SDIR, f"{r['name']}_s{s}.extxyz")
        if not os.path.exists(src): missing.append(src); continue
        st = AseAtomsAdaptor.get_structure(read(src))
        if any(not site.is_ordered for site in st): raise RuntimeError(f'partial occupancy in {src}')
        dst = os.path.join(OUT, f"{r['name']}_s{s}.cif")
        st.to(filename=dst)
        jobs.append({'name': r['name'], 'seed': s, 'cif': dst, 'formula': st.composition.reduced_formula,
                     'n_atoms': len(st), 'n_Li': int(st.composition['Li'])})
json.dump({'n_records': len(keep), 'n_jobs': len(jobs), 'missing': missing, 'jobs': jobs},
          open(os.path.join(ROOT, 'experiments/dd_round10/jobs.json'), 'w'), indent=1)
print('records', len(keep), 'cif files', len(jobs), 'missing', len(missing))
na = sorted(j['n_atoms'] for j in jobs); print('atoms per cell: min', na[0], 'median', na[len(na)//2], 'max', na[-1])
