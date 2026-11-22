"""Check src/fast_oxi_guess against pymatgen (run with experiments/dd_venv/bin/python -I src/fast_oxi_guess_check.py)."""
import json, os, random, sys, time
from itertools import combinations_with_replacement
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pymatgen.core import Composition
from pymatgen.core.periodic_table import Element, Species
import fast_oxi_guess as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
# 1) per-element enumeration vs brute force (pymatgen's loop body), random states and counts
rng = random.Random(0); bad = 0; n_cases = 0
els = ['N', 'S', 'P', 'Sb', 'Ge', 'Sn', 'Fe', 'O', 'Cl', 'Se', 'Ti', 'Nb', 'V', 'Mn', 'Br', 'I', 'Bi', 'Cu']
prob = F._oxi_prob()
for _ in range(400):
    el = rng.choice(els); ox = Element(el).icsd_oxidation_states or Element(el).common_oxidation_states
    n = rng.randint(1, 14)
    sums, scores = [], {}
    for combo in combinations_with_replacement(ox, n):
        s = sum(combo)
        if s not in sums: sums.append(s)
        sc = sum(prob.get(Species(el, o), 0) for o in combo)
        if s not in scores or sc > scores.get(s, 0): scores[s] = sc
    a, b = F.element_sums(el, tuple(ox), n)
    n_cases += 1; bad += (a != sums or b != scores)
out['element_level'] = {'cases': n_cases, 'mismatches': bad}
# 2) full first guess vs pymatgen on random small compositions
pool = ['Li', 'Na', 'N', 'S', 'P', 'Sb', 'Ge', 'Sn', 'O', 'Cl', 'Se', 'Ti', 'Zn', 'La', 'Zr', 'Al', 'Si', 'B', 'Br', 'I', 'Nb', 'Ta', 'Ga', 'In', 'Y', 'F', 'H', 'C', 'Fe', 'Mn']
bad2, n2, mism = 0, 0, []
for _ in range(500):
    k = rng.randint(2, 4)
    comp = Composition({e: rng.randint(1, 8) for e in rng.sample(pool, k)})
    g = comp.oxi_state_guesses()
    ref = g[0] if g else None
    got = F.first_guess(comp)
    n2 += 1
    if ref != got:
        bad2 += 1; mism.append((comp.formula, ref, got))
out['composition_level'] = {'cases': n2, 'mismatches': bad2, 'examples': mism[:5]}
# 3) all oxidation dicts already computed with pymatgen for the cohort (oxi_cache), via the dd_fast path
import dd_fast
cdir = os.path.join(ROOT, 'experiments', 'dd_round10', 'oxi_cache')
bad3, n3 = 0, 0; t0 = time.time()
for f in sorted(os.listdir(cdir)):
    c = json.load(open(os.path.join(cdir, f)))
    got = dd_fast._oxidation_dict_fast(Composition(c['formula']))
    n3 += 1; bad3 += got != c['oxidation_dict']
out['cohort_cache'] = {'compositions': n3, 'mismatches': bad3, 'seconds': round(time.time() - t0, 1)}
print(json.dumps(out, indent=1))
os.makedirs(os.path.join(ROOT, 'experiments', 'dd_round10', 'port_validation'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments', 'dd_round10', 'port_validation', 'oxi_guess_check.json'), 'w'), indent=1)
