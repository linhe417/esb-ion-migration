"""Create stoichiometric, geometrically screened LGPS starting guesses, not equilibrated states."""
from pathlib import Path
import json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/vendor'))
from ase import Atoms
from ase.io import read, write
from src.crystal_pilot import site_species, digest

def main():
    p = ROOT/'data/processed/crystal_pilot/structures/mtn.cif'
    a = read(p); sp = site_species(a)
    li = np.array([i for i,s in enumerate(sp) if 'Li' in s])
    li_w = np.array([sp[i]['Li'] for i in li])
    mixed = [i for i,s in enumerate(sp) if 'Ge' in s]
    fixed = [i for i,s in enumerate(sp) if 'Li' not in s and 'Ge' not in s]
    distance = a.get_all_distances(mic=True)
    output = ROOT/'data/processed/crystal_pilot/md_starting_guesses'
    output.mkdir(exist_ok=True)
    records = []
    for seed in [17, 42, 2026]:
        rng = np.random.default_rng(seed); chosen = None
        for trial in range(10000):
            # Occupancy-biased order followed by exclusion of too-close split sites.
            order = li[np.argsort(-np.log(rng.random(len(li)))/li_w)]
            selected = []
            for i in order:
                if (not selected or distance[i, selected].min() >= 1.5) and distance[i, mixed+fixed].min() >= 1.5:
                    selected.append(int(i))
                    if len(selected) == 20: break
            if len(selected) == 20:
                chosen = selected; break
        if chosen is None: raise RuntimeError('No valid 20-Li configuration; no fallback to overlapping sites')
        ge = set(rng.choice(mixed, size=2, replace=False).tolist())
        inds = chosen + mixed + fixed
        symbols = ['Li']*len(chosen) + ['Ge' if i in ge else 'P' for i in mixed] + [next(iter(sp[i])) for i in fixed]
        b = Atoms(symbols, positions=a.positions[inds], cell=a.cell, pbc=True)
        b.info.update({'status': 'geometrically_screened_starting_guess_unrelaxed', 'seed': seed})
        dest = output/f'LGPS_seed{seed}.extxyz'; write(dest, b)
        d = b.get_all_distances(mic=True); np.fill_diagonal(d, np.inf)
        records.append({'seed': seed, 'path': str(dest.relative_to(ROOT)), 'sha256': digest(dest),
                        'formula': b.get_chemical_formula(), 'n_atoms': len(b),
                        'minimum_distance_A': float(d.min()), 'source_cif_sha256': digest(p),
                        'equilibrated': False, 'experimental_disorder_distribution_reproduced': False,
                        'note': 'one primitive-cell ordering; repeat is periodic, not independent supercell disorder; validate energies/forces, relax, and compare larger independently ordered cells'})
    (output/'manifest.json').write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))

if __name__ == '__main__': main()
