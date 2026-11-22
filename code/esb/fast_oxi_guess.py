"""Exact fast replacement for pymatgen Composition.oxi_state_guesses()[0] with default arguments.

pymatgen (Composition._get_oxi_state_guesses) enumerates, for every element, all
combinations_with_replacement(oxidation_states, n_atoms) of the *unreduced* composition. For the round-10
integer supercells this is ~1e7 combinations per element (e.g. 64 N atoms x 6 states) and takes 10-60 min.
What the enumeration produces per element is only
  (a) the list of reachable oxidation-state sums, in order of first appearance, and
  (b) the best score per sum, where score = sum of integer ICSD occurrence counts (additive, exact).
Both follow from the count vectors (c_0..c_{k-1}), sum c = n: combinations_with_replacement yields index
tuples in lexicographic order, i.e. count vectors in descending lexicographic order, so the first appearance of
a sum is the lexicographically largest count vector reaching it. (a) and (b) are computed by dynamic
programming over (state index, atoms left); the charge-balance product and the stable ranking are then done
exactly as in pymatgen. Checked against pymatgen in experiments/dd_round10/port_validation/oxi_guess_check.json.
"""
import os
from itertools import product

import numpy as np
from monty.serialization import loadfn
from pymatgen.core.periodic_table import Element, Species
import pymatgen.core.composition as _pmc

_OXI_PROB = None
NEG = np.iinfo(np.int64).min // 4


def _oxi_prob():
    global _OXI_PROB
    if _OXI_PROB is None:
        d = loadfn(os.path.join(os.path.dirname(_pmc.__file__), "..", "analysis", "icsd_bv.yaml"))
        _OXI_PROB = {Species.from_str(sp): v for sp, v in d["occurrence"].items()}
    return _OXI_PROB


def element_sums(el, oxids, n):
    """(sums in first-appearance order, {sum: best score}) as pymatgen's enumeration would give."""
    k = len(oxids)
    if k == 0 or n == 0:
        return ([0], {0: 0}) if n == 0 else ([], {})
    prob = _oxi_prob()
    p = [prob.get(Species(el, o), 0) for o in oxids]
    lo, hi = min(0, min(oxids)) * n, max(0, max(oxids)) * n     # covers every partial sum (0..n atoms)
    W = hi - lo + 1
    # best[j][m][s - m*lo_off]: max score using states j..k-1, exactly m atoms, total s ; NEG = unreachable
    best = [[None] * (n + 1) for _ in range(k + 1)]
    for m in range(n + 1):
        a = np.full(W, NEG, dtype=np.int64)
        if m == 0:
            a[0 - lo] = 0
        best[k][m] = a
    for j in range(k - 1, -1, -1):
        o, pj = oxids[j], p[j]
        for m in range(n + 1):
            a = np.full(W, NEG, dtype=np.int64)
            for c in range(m + 1):
                b = best[j + 1][m - c]
                sh = c * o
                if abs(sh) >= W:
                    continue
                if sh >= 0:
                    src, dst = b[:W - sh] if sh else b, slice(sh, W)
                else:
                    src, dst = b[-sh:], slice(0, W + sh)
                cand = np.where(src > NEG, src + c * pj, NEG)
                np.maximum(a[dst], cand, out=a[dst])
            best[j][m] = a
    top = best[0][n]
    sums = [int(i + lo) for i in np.nonzero(top > NEG)[0]]
    scores = {s: int(top[s - lo]) for s in sums}

    def vector(s):                     # lexicographically largest count vector reaching s
        vec, m, rem = [], n, s
        for j in range(k):
            o = oxids[j]
            for c in range(m, -1, -1):
                r = rem - c * o
                if j == k - 1:
                    ok = (c == m and r == 0)
                else:
                    ok = lo <= r <= hi and best[j + 1][m - c][r - lo] > NEG
                if ok:
                    vec.append(c); m -= c; rem = r; break
        return tuple(vec)
    order = sorted(sums, key=vector, reverse=True)
    return order, scores


def first_guess(comp, target_charge=0):
    """Composition.oxi_state_guesses()[0] (default arguments), or None when no charge-balanced solution."""
    if len(comp.elements) == 1:
        return {comp.elements[0].symbol: 0.0}
    if not all(amt == int(amt) for amt in comp.values()):
        raise ValueError("Charge balance analysis requires integer values in Composition!")
    el_amt = comp.get_el_amt_dict()
    elements = list(el_amt)
    el_sums, el_scores = [], []
    for el in elements:
        oxids = Element(el).icsd_oxidation_states or Element(el).common_oxidation_states
        s, sc = element_sums(el, tuple(oxids), int(el_amt[el]))
        el_sums.append(s); el_scores.append(sc)
    if any(len(s) == 0 for s in el_sums):
        return None
    best, best_x = None, None
    last = el_scores[-1]
    for pre in product(*el_sums[:-1]):          # product order; the last sum is fixed by charge balance
        v = target_charge - sum(pre)
        if v != int(v) or int(v) not in last:
            continue
        x = pre + (int(v),)
        score = 0
        for idx, val in enumerate(x):
            score += el_scores[idx][val]
        if best is None or score > best:         # first maximum in product order = stable sort, reverse=True
            best, best_x = score, x
    if best_x is None:
        return None
    return {el: v / el_amt[el] for el, v in zip(elements, best_x)}
