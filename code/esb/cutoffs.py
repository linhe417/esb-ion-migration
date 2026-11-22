"""First-neighbour cut-offs r_c(m, e) (Algorithm 1, step 4).

The values in esb/data/S5_<ion>.csv are the '1st_neigh_cutoff' column of supplementary Table S5 of
R. S. Saravanan et al., Adv. Mater. (2026) e75410, doi:10.1002/adma.75410. See README (third-party data).
"""
from functools import lru_cache
from importlib import resources
import csv
import io


@lru_cache(None)
def cutoffs(ion):
    if ion not in ('Li', 'Na', 'K', 'Mg'):
        raise ValueError('specification v1.0 defines cut-offs only for Li, Na, K and Mg')
    txt = resources.files('esb').joinpath(f'data/S5_{ion}.csv').read_text(encoding='utf-8')
    # empty entries mean 'no cut-off': such elements do not enter the steric term (step 4)
    return {r['Element']: float(r['1st_neigh_cutoff']) if r['1st_neigh_cutoff'].strip() else float('nan')
            for r in csv.DictReader(io.StringIO(txt))}
