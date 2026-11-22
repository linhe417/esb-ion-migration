"""Round 10: fast port of the authors' distance-contraction (Δd) pipeline.

Source: dc_core.run_pipeline, github.com/Rama-MSE-UMD/Distance-contraction-descriptor, commit 4df540b,
MIT licence (Saravanan et al., Adv. Mater. 2026). Only the 'path' reference scheme (the paper's) is ported.

The algorithm and every decision rule are kept. What changes is how the numbers are obtained:
  * one periodic framework point cloud per structure replaces a pymatgen neighbour search for every trial
    position (dc_core: ~600 searches per path);
  * the 360 trial directions and all transverse offsets are evaluated as arrays;
  * symmetry matching compares each pair against all unique paths at once;
  * the percolation scan finds the first path count reaching each dimensionality by bisection
    (connectivity can only grow as paths are added) and labels components instead of re-running DFS.
To keep the floating-point results identical, every quantity that enters a comparison is computed with the
operations dc_core uses:
  * site coordinates by one-row np.dot (what pymatgen's Lattice does; batched matmul is not bitwise equal);
  * endpoint bond distances and PeriodicSite.distance by the same pymatgen calls on identical arrays;
  * np.linalg.norm of 3-vectors by (x*x + y*y) + z*z, which is bitwise equal on this machine
    (checked on 2e5 random vectors).
Remaining source of difference: whether a neighbour lying within ~1e-15 Å of a cutoff radius is counted.
Validation against dc_core outputs: experiments/dd_round10/port_validation/.

Usage:
  dd_venv/bin/python -I src/dd_fast.py <cif> <ion> <out_json>
  dd_venv/bin/python -I src/dd_fast.py --batch <jobs.json> <out_dir> [workers]
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json, math, sys, time, warnings
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pymatgen.io.cif import CifParser
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import PeriodicNeighbor
from pymatgen.core.periodic_table import Element, Species
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I drops the script dir; needed for fast_oxi_guess
VENDOR = os.path.join(ROOT, "experiments", "dd_vendor", "repo")

# dc_core constants
OXI_STATE = {"Li": 1, "Na": 1, "Mg": 2, "K": 1, "Ca": 2, "Al": 3, "Zn": 2}
ION_PARAMS = {
    "Li": {"cutoff_prefactor": 2.0, "ionic_radius": 0.60, "dist_cutoff": 0.65},
    "Na": {"cutoff_prefactor": 1.5, "ionic_radius": 1.00, "dist_cutoff": 0.65},
    "Mg": {"cutoff_prefactor": 2.0, "ionic_radius": 0.72, "dist_cutoff": 0.65},
    "K":  {"cutoff_prefactor": 1.5, "ionic_radius": 1.38, "dist_cutoff": 0.65},
    "Ca": {"cutoff_prefactor": 2.0, "ionic_radius": 1.00, "dist_cutoff": 0.65},
    "Al": {"cutoff_prefactor": 2.0, "ionic_radius": 0.54, "dist_cutoff": 0.65},
    "Zn": {"cutoff_prefactor": 2.0, "ionic_radius": 0.6,  "dist_cutoff": 0.65},
}
R_CUT, STEP_AWAY, STEP_OPT, MAX_BOUND = 5.0, 1.0, 0.05, 2.5   # find_average_away_vector / optimize_ion_position
TOL = 1e-8                                                    # pymatgen numerical_tol on sphere radii
_THETA = np.linspace(0, 2 * np.pi, 360, endpoint=False)
COS = np.array([np.cos(t) for t in _THETA])                   # same scalar calls as dc_core
SIN = np.array([np.sin(t) for t in _THETA])
CON_RANGE = set(round(i, 3) for i in np.arange(8.0, 100, 0.001))
MOST_COMMON_OXI = {el.symbol: (el.common_oxidation_states[0] if el.common_oxidation_states else None)
                   for el in Element}
ANALYSIS_SLACK = 0.5          # dc_core _analyse_ts sphere = max(na_cat_dist) + 0.5


def _norm(d):
    """np.linalg.norm over the last axis of (..., 3), bitwise equal to dc_core's calls."""
    return np.sqrt((d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1]) + d[..., 2] * d[..., 2])


class _PairKey(tuple):
    """Tuple of two site ids carrying the hash of the corresponding frozenset of pymatgen sites."""

    def __hash__(self):
        return self.h


OXI_CACHE = os.path.join(ROOT, "experiments", "dd_round10", "oxi_cache")


def _oxidation_dict(structure):
    """dc_core's oxidation-state assignment (verbatim), cached by exact composition.

    Composition.oxi_state_guesses depends only on the composition and takes 10+ s for the cohort's
    multi-cation formulas; the three integer orderings of a record share their composition.
    """
    import hashlib
    key = hashlib.sha1(structure.composition.formula.encode()).hexdigest()[:16]
    path = os.path.join(OXI_CACHE, f"{key}.json")
    if os.path.exists(path):
        c = json.load(open(path))
        if c["formula"] == structure.composition.formula:
            return c["oxidation_dict"]
    oxidation_dict = _oxidation_dict_fast(structure.composition)
    os.makedirs(OXI_CACHE, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump({"formula": structure.composition.formula, "oxidation_dict": oxidation_dict}, fh)
    os.replace(tmp, path)
    return oxidation_dict


def _oxidation_dict_fast(comp):
    """dc_core: struct_oxi.add_oxidation_state_by_guess(), fallback to the most common states, then
    {element: oxi_state}. The result depends only on the composition, so it is evaluated on one site per
    element (in composition order); the guess itself comes from src/fast_oxi_guess.py (exact, checked)."""
    from pymatgen.core import Lattice, Structure
    from fast_oxi_guess import first_guess
    els = [e.symbol for e in comp.elements]
    s = Structure(Lattice.cubic(10.0), els, [[(i + 0.5) / len(els)] * 3 for i in range(len(els))])
    guess = first_guess(comp) or {e.symbol: 0 for e in comp}       # pymatgen: oxi_guess or [{...: 0}]
    s.add_oxidation_state_by_element(guess)
    if not len({x.oxi_state for x in s.species}) > 1:
        s.add_oxidation_state_by_element(MOST_COMMON_OXI)
    return {site.specie.element.symbol: site.specie.oxi_state for site in s}


def _shift_atoms(structure, el):          # dc_core.shift_atoms, verbatim
    shifted = structure.copy()
    for site in shifted:
        if site.species.elements[0].symbol == el:
            if any(c > 0.99 for c in site.frac_coords):
                site.frac_coords = [abs(c - 1.0) if c > 0.99 else c for c in site.frac_coords]
    return shifted


class _Cloud:
    """All periodic images of the framework (non-mobile) atoms that any hop can reach."""

    def __init__(self, latt, fw_frac, fw_el, reach):
        M = latt.matrix
        vol = abs(np.linalg.det(M))
        spacing = [vol / np.linalg.norm(np.cross(M[(i + 1) % 3], M[(i + 2) % 3])) for i in range(3)]
        n = [int(math.ceil(reach / s)) + 1 for s in spacing]
        imgs = np.array(list(product(*[range(-k, k + 1) for k in n])), dtype=float)
        frac = (fw_frac[None, :, :] + imgs[:, None, :]).reshape(-1, 3)   # = frac_points[idx] + images
        self.frac = frac
        self.cart = np.array([np.dot(f, M) for f in frac])               # = PeriodicNeighbor.coords
        self.atom = np.tile(np.arange(len(fw_frac)), len(imgs))
        self.el = np.tile(np.asarray(fw_el, dtype=object), len(imgs))
        self.tree = cKDTree(self.cart)
        self.lo = fw_frac.min(0) - n
        self.hi = fw_frac.max(0) + n
        self.spacing = np.array(spacing)
        self.latt = latt

    def ball(self, centre_frac, centre_cart, r):
        span = r / self.spacing
        if np.any(centre_frac - span < self.lo) or np.any(centre_frac + span > self.hi):
            raise RuntimeError("framework cloud too small for this hop")
        return np.asarray(self.tree.query_ball_point(centre_cart, r), dtype=int)


def run(cif, ion="Li", max_path_length=7.0, nimages=5):
    T = {}; t0 = time.time()
    params = ION_PARAMS[ion]
    distance_cutoff = params["cutoff_prefactor"] * params["ionic_radius"]
    bond_std = pd.read_csv(os.path.join(VENDOR, f"{ion}_bond_stddev.csv"))
    mean_lookup = bond_std.set_index("Element")["Mean_Distance"]

    # ── structure preparation (dc_core verbatim) ─────────────────────────────
    structure = CifParser(cif).get_structures(primitive=False)[0]

    def _sc_reps(length):
        return 1 if length in CON_RANGE else math.ceil(10 / math.ceil(length))
    struct = structure.copy()
    struct.make_supercell([_sc_reps(struct.lattice.a), _sc_reps(struct.lattice.b), _sc_reps(struct.lattice.c)])
    try:
        _ = struct.sites[0].specie.oxi_state
        struct.remove_oxidation_states()
    except Exception:
        pass
    struct = _shift_atoms(struct, ion)
    struct = struct.sort(key=lambda s: (0 if ion in str(s.specie) else 1, s.specie.X))
    struct_ref = struct.copy()
    latt = struct_ref.lattice
    M = latt.matrix

    # ── candidate hop pairs (dc_core verbatim; set order identical) ──────────
    sid = {id(s): i for i, s in enumerate(struct_ref)}
    na_sites = [s for s in struct_ref if ion in s.species_string]
    initial_final_pairs = []
    for na_site in na_sites:
        for nbr in struct_ref.get_sites_in_sphere(na_site.coords, max_path_length,
                                                  include_index=True, include_image=True):
            if ion in nbr.species_string and nbr != na_site:
                initial_final_pairs.append([na_site, nbr])
    def _idx(site):
        return int(site.index) if isinstance(site, PeriodicNeighbor) else sid[id(site)]

    # dc_core: unique_pairs = {frozenset(sorted(p)) for p in initial_final_pairs}; pairs = [list(p) ...].
    # All mobile-ion sites hash alike (pymatgen: sum of Z), so that set does O(N^2) PeriodicSite.__eq__ calls.
    # The set's iteration order depends only on the hash values, the insertion order and the outcomes of
    # the equality tests, so a stand-in key with the same hash and the same equality outcome (a site equals
    # another iff same index and same periodic image) yields the same order, and the same retained pair.
    def _site_id(site):
        if isinstance(site, PeriodicNeighbor):
            return (int(site.index), tuple(int(round(x)) for x in site.image))
        return (sid[id(site)], (0, 0, 0))
    seen = set()
    for k, p in enumerate(initial_final_pairs):
        key = _PairKey(sorted(_site_id(x) for x in p))
        key.h = hash(frozenset(sorted(p))); key.k = k
        seen.add(key)
    pairs = [list(frozenset(sorted(initial_final_pairs[key.k]))) for key in seen]
    T["pairs"] = time.time() - t0

    # ── symmetry reduction (dc_core.symmetry_paths, vectorised over unique paths) ─
    try:
        ops = SpacegroupAnalyzer(struct_ref, symprec=0.01).get_symmetry_operations()
    except Exception:
        ops = SpacegroupAnalyzer(struct_ref, symprec=0.001).get_symmetry_operations()
    tol = round(0.5, 1)
    mapping = [-1] * len(pairs)
    P = np.empty((max(len(pairs), 1), 2, 3))
    U = []
    for i, pr in enumerate(pairs):
        f0, f1 = pr[0].frac_coords, pr[1].frac_coords
        hit = -1
        if U:
            Pk = P[:len(U)]
            thr = tol + 1e-05 * np.abs(Pk)            # np.allclose(t, p, atol=tol): |t-p| <= atol + rtol*|p|
            for op in ops:
                t = np.array([np.dot(op.operate(f0), M), np.dot(op.operate(f1), M)])
                ok = np.all(np.abs(t - Pk) <= thr, axis=(1, 2))
                if ok.any():
                    hit = int(np.argmax(ok)); break
        if hit >= 0:
            mapping[i] = hit
        else:
            mapping[i] = len(U)
            P[len(U)] = [np.dot(f0, M), np.dot(f1, M)]
            U.append(i)
    T["symmetry"] = time.time() - t0 - T["pairs"]

    # ── oxidation states, anion, cation groups, reference cut-offs (dc_core verbatim) ─
    oxidation_dict = _oxidation_dict(structure)
    struct_orig = struct_ref.copy()
    struct_orig.add_oxidation_state_by_element(oxidation_dict)
    anions = {el: ox for el, ox in oxidation_dict.items() if ox < 0}
    anion_symbol = next((el for el in ["O", "S", "Cl", "Br", "I", "F"] if el in anions), next(iter(anions), None))
    if anion_symbol is None:
        raise TypeError("no anion: dc_core fails at the anion print")
    cation_groups = {}
    for site in struct_orig.sites:
        if site.specie.oxi_state > 0:
            cation_groups.setdefault(site.specie.symbol, []).append(site)
    if ion not in cation_groups:
        raise KeyError(f"{ion} not a cation: dc_core fails at min_distances_by_element[{ion}]")
    struct_nooxi = struct_orig.copy()
    struct_nooxi.remove_oxidation_states()
    labels = [s.species_string for s in struct_nooxi.sites]
    dm = pd.DataFrame(struct_nooxi.distance_matrix, columns=labels, index=labels)
    na_cat_dist = {}
    for el in cation_groups:
        if el == ion:
            val = dm.loc[ion, el]
            na_cat_dist[el] = (val.apply(lambda x: x.nsmallest(2).iloc[-1]).min()
                               if isinstance(val, pd.DataFrame) else sorted(val)[1])
        else:
            sl = dm[ion].loc[el]
            na_cat_dist[el] = sl.min().min() if isinstance(sl, pd.DataFrame) else sl.min()
    neigh_cutoff = max(na_cat_dist.values())
    r_ts = max(na_cat_dist.values()) + ANALYSIS_SLACK
    comp_el = [Species(s).element.symbol for s in struct_orig.composition.as_dict()]
    scan_keys = [k for k in dict.fromkeys(list(na_cat_dist) + [anion_symbol] + comp_el) if k != ion]
    ana_keys = [k for k in comp_el if k != ion]
    cat_keys = [k for k in cation_groups if k != ion]

    # ── framework arrays and point cloud ────────────────────────────────────
    base_frac = struct_ref.frac_coords
    sp = [s.specie.symbol for s in struct_ref]
    li_idx = [i for i, s in enumerate(sp) if s == ion]
    fw_idx = [i for i, s in enumerate(sp) if s != ion]
    fw_el = [sp[i] for i in fw_idx]
    fw_frac = base_frac[fw_idx]
    all_elements = sorted(set(sp))
    reach = 0.5 * max_path_length + MAX_BOUND + 0.1 + max(R_CUT, r_ts) + 0.2
    cloud = _Cloud(latt, fw_frac, fw_el, reach + 0.5 * max_path_length + 0.2)
    T["setup"] = time.time() - t0 - T["pairs"] - T["symmetry"]

    X = np.arange(nimages + 2) / (nimages + 1)          # Structure.interpolate(nimages=nimages+1)
    X5 = np.arange(7) / 6                               # dc_core pre-generates paths with nimages=5

    def interp(pr, xs):
        s, e = pr[0].frac_coords, pr[1].frac_coords
        vec = 1 * (e - s)
        F = [s + x * vec for x in xs]
        return F, [latt.get_cartesian_coords(f) for f in F]

    def path_avg(pr, F, C):          # dc_core.path_bond_distances_cutoff on the two end images
        excl = {_idx(pr[0]), _idx(pr[1])}
        mig = [j for j in li_idx if j not in excl]
        other = base_frac[mig + fw_idx]
        lab = [ion] * (1 + len(mig)) + fw_el
        nd = defaultdict(lambda: [None])
        for Fk, Ck in ((F[0], C[0]), (F[-1], C[-1])):
            arr = np.vstack([Fk[None, :], other])
            for el in all_elements:
                nd.setdefault((ion, el), [None])
            for _fc, dist, j, _img in latt.get_points_in_sphere(arr, Ck, 5.0):
                key = (ion, lab[j])
                nd[key] = [round(dist, 3)] if nd[key] == [None] else nd[key] + [round(dist, 3)]
        out = {}
        for pair_, distances in nd.items():
            m = mean_lookup.get(pair_[1])
            min_dist = min(distances) or m or na_cat_dist[pair_[1]]
            filtered = [d for d in distances if d and d <= min_dist + 0.7] or [min_dist]
            out[pair_[1]] = float(np.mean(filtered))
        return out

    # ── per-path analysis (symmetry-unique paths) ───────────────────────────
    vals, vals_cat, vals_an = [], [], []
    n = nimages + 2
    disps = {}                       # trial offsets per image: np.arange(bound[0], bound[1] + step, step)
    for direction, mb in (("pos", MAX_BOUND), ("neg", -MAX_BOUND)):
        d_ = np.linspace(0, mb, (n + 1) // 2).tolist() + np.linspace(mb, 0, n // 2 + 1).tolist()[1:]
        bounds = [(0, d) if direction == "pos" else (d, 0) for d in d_]
        disps[direction] = [np.arange(b0, b1 + STEP_OPT, STEP_OPT) for b0, b1 in bounds]

    for pi in U:
        pr = pairs[pi]
        F, C = interp(pr, X)
        pavg = path_avg(pr, F, C)
        fc_arr = np.array(F)
        fc_unw = [fc_arr[0]]
        for fc in fc_arr[1:]:
            d = fc - fc_unw[-1]; d -= np.round(d)
            fc_unw.append(fc_unw[-1] + d)
        cart_arr = np.array(fc_unw) @ M
        interp_vec = cart_arr[-1] - cart_arr[0]
        interp_vec /= np.linalg.norm(interp_vec)

        mid_f = 0.5 * (F[0] + F[-1]); mid_c = 0.5 * (C[0] + C[-1])
        hop = float(np.linalg.norm(C[-1] - C[0]))
        ids = cloud.ball(mid_f, mid_c, 0.5 * hop + MAX_BOUND + 0.1 + max(R_CUT, r_ts) + 0.2)
        cc, cel, cfr, cat = cloud.cart[ids], cloud.el[ids], cloud.frac[ids], cloud.atom[ids]
        cref = np.array([pavg[e] for e in cel]) if len(ids) else np.zeros(0)
        is_an = cel == anion_symbol

        def keep(include_anion):     # dc_core 'excluded' set: {ion} or {ion, anion}
            return ~is_an if include_anion else np.ones(len(ids), bool)

        # neighbours of the unshifted ion in each image, within R_CUT
        dimg = [_norm(cc - C[k]) for k in range(n)]

        # Step A/B: common transverse direction per mode
        tvec = {}
        for mode in ("cation", "all"):
            kp = keep(mode == "all")
            iu = interp_vec / np.linalg.norm(interp_vec)
            ref = np.array([1., 0., 0.]) if abs(iu[0]) < 0.9 else np.array([0., 1., 0.])
            u = np.cross(iu, ref); u /= np.linalg.norm(u)
            v = np.cross(iu, u); v /= np.linalg.norm(v)
            cand = COS[:, None] * u + SIN[:, None] * v
            total = np.zeros(3); num = 0
            for k in range(n):
                nb = kp & (dimg[k] <= R_CUT + TOL)
                if not nb.any():
                    continue
                disp = C[k] + STEP_AWAY * cand
                dev = cref[nb][None, :] - _norm(cc[nb][None, :, :] - disp[:, None, :])
                total += cand[int(np.argmin(dev.max(axis=1)))]
                num += 1
            if num == 0 or np.linalg.norm(total) < 1e-6:
                tvec[mode] = None; continue
            total /= np.linalg.norm(total)
            dot = np.dot(total, interp_vec)
            if abs(dot) > 0.95:
                tvec[mode] = None; continue
            tr = total - dot * interp_vec
            tvec[mode] = tr / np.linalg.norm(tr)

        cache = {}

        def site_eval(mf, mc, r, keys):
            """{element: max(ref - distance)} over framework neighbours within r (None if none)."""
            ck = (mf.tobytes(), r)
            if ck in cache:
                return cache[ck]
            dmy = _norm(cc - mc)
            inside = dmy <= r + TOL
            out = {}
            for el in keys:
                m = inside & (cel == el)
                if not m.any():
                    out[el] = None; continue
                j = np.nonzero(m)[0]
                dmin = dmy[j].min()
                atoms = np.unique(cat[j[dmy[j] <= dmin + 1e-7]])
                jj = j[np.isin(cat[j], atoms)]
                dex = min(latt.get_distance_and_image(mf, cfr[q])[0] for q in jj)  # PeriodicSite.distance
                out[el] = pavg[el] - dex
            cache[ck] = out
            return out

        results = {}
        for mode in ("cation", "all"):
            kp = keep(mode == "all")
            for direction in ("pos", "neg"):
                if tvec[mode] is None:
                    msites = [(F[k], C[k]) for k in range(n)]
                else:
                    th = tvec[mode] / np.linalg.norm(tvec[mode])
                    msites = []
                    for k in range(n):
                        xs = disps[direction][k]
                        nc = C[k] + xs[:, None] * th
                        sel = kp & (dimg[k] <= R_CUT + MAX_BOUND + 0.1 + TOL)
                        if sel.any():
                            dd = _norm(cc[sel][None, :, :] - nc[:, None, :])
                            inc = dd <= R_CUT + TOL
                            dev = np.where(inc, cref[sel][None, :] - dd, -np.inf)
                            score = dev.max(axis=1)
                            score[~inc.any(axis=1)] = 0.0
                        else:
                            score = np.zeros(len(xs))
                        bx = xs[int(np.argmin(score))]
                        of = latt.get_fractional_coords(C[k] + bx * th)
                        msites.append((of, latt.get_cartesian_coords(of)))
                # TS image = largest contraction over images (zero for an element with no neighbour)
                tab = np.array([[(lambda v: 0 if v is None else v)(site_eval(mf, mc, neigh_cutoff, scan_keys)[el])
                                 for (mf, mc) in msites] for el in scan_keys], dtype=float)
                flat = int(np.argmax(tab.ravel()))
                results[f"{mode}_{direction}"] = (tab.ravel()[flat], flat % n, msites)
        best_key = min(results, key=lambda k_: results[k_][0])
        _, ts_idx, msites = results[best_key]
        mf, mc = msites[ts_idx]
        ana = site_eval(mf, mc, r_ts, ana_keys)
        v_all = [ana[k] for k in ana_keys if ana[k] is not None]
        v_cat = [ana[k] for k in cat_keys if ana.get(k) is not None]
        v_an = [ana[anion_symbol]] if ana.get(anion_symbol) is not None else []
        vals.append(max(v_all) if v_all else 0.0)
        vals_cat.append(max(v_cat) if v_cat else 0.0)
        vals_an.append(max(v_an) if v_an else 0.0)
    T["paths"] = time.time() - t0 - sum(T.values())

    # ── percolation dimensionality (dc_core._dim_analysis, exact by bisection) ─
    low = pd.DataFrame({"Max_contraction_path": [vals[m] for m in mapping]})
    sorted_df = low.sort_values(by=["Max_contraction_path"])
    order = sorted_df.index.to_numpy()                      # pair indices (NEB1 - 1) in scan order
    vsorted = sorted_df["Max_contraction_path"].to_numpy()
    newL = Lattice(np.dot(np.diag((3, 3, 3)), M))
    nM, nI = newL.matrix, newL.inv_matrix
    shifts = [i * M[0] + j * M[1] + k * M[2] for i in range(3) for j in range(3) for k in range(3)]
    keys_seen, site_step, reps = set(), [], []
    for step, pi in enumerate(order, 1):
        F5, C5 = interp(pairs[pi], X5)
        for c in C5:
            key = tuple(np.round(c, 6))
            if key in keys_seen:
                continue
            keys_seen.add(key); site_step.append(step)
            reps.append([np.dot(np.dot(c + s_, nI), nM) for s_ in shifts])   # PeriodicSite cart -> frac -> cart
    site_step = np.array(site_step, dtype=int)
    REP = np.array(reps).reshape(-1, 27, 3) if reps else np.zeros((0, 27, 3))
    thr_lo = [nM[a, a] / 3 for a in range(3)]
    thr_hi = [2 * nM[a, a] / 3 for a in range(3)]
    dim_cache = {}

    def dim_at(k):
        if k in dim_cache:
            return dim_cache[k]
        pts = REP[site_step <= k].reshape(-1, 3)
        pr_ = cKDTree(pts).query_pairs(distance_cutoff, output_type="ndarray")
        g = coo_matrix((np.ones(len(pr_)), (pr_[:, 0], pr_[:, 1])), shape=(len(pts), len(pts)))
        _, lab = connected_components(g, directed=False)
        dim = 0
        for a in range(3):
            s_ = np.unique(lab[pts[:, a] < thr_lo[a]]); e_ = np.unique(lab[pts[:, a] > thr_hi[a]])
            dim += bool(np.intersect1d(s_, e_).size)
        dim_cache[k] = dim
        return dim

    N = len(order)
    rel = {}
    if N:
        def first_k(t):
            if dim_at(1) >= t:
                return 1
            lo, hi = 1, min(2, N)
            while hi < N and dim_at(hi) < t:
                lo, hi = hi, min(2 * hi, N)
            if dim_at(hi) < t:
                return None
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if dim_at(mid) >= t:
                    hi = mid
                else:
                    lo = mid
            return hi
        events = sorted({1} | {k for k in (first_k(t) for t in (1, 2, 3)) if k is not None})
        for k in events:
            d = dim_at(k)
            if d not in rel:
                rel[d] = float(vsorted[k - 1])
            if d == 3:
                break
        for missing in (2, 1, 0):
            if missing not in rel:
                for higher in range(missing + 1, 4):
                    if higher in rel:
                        rel[missing] = rel[higher]; break
    T["dims"] = time.time() - t0 - sum(T.values())
    return {"status": "ok", "engine": "dd_fast (port of dc_core 4df540b)",
            "formula": structure.composition.reduced_formula,
            "dim_path": {int(k): float(v) for k, v in sorted(rel.items())},
            "n_pairs": len(pairs), "n_unique_paths": len(U), "n_symmops": len(ops),
            "n_connectivity_checks": len(dim_cache),
            "path_dd": [float(x) for x in vals], "path_dd_cation": [float(x) for x in vals_cat],
            "path_dd_anion": [float(x) for x in vals_an],
            # bookkeeping only (added 2026-11-12 for round 14b; does not affect any value above):
            # endpoints of every hop pair (fractional, second endpoint includes its periodic image) and the
            # index of its symmetry-unique path in path_dd; lattice of struct_ref.
            "pair_frac": [[[float(x) for x in pr[0].frac_coords], [float(x) for x in pr[1].frac_coords]] for pr in pairs],
            "pair_to_unique": [int(m) for m in mapping],
            "lattice": [[float(x) for x in row] for row in M],
            "timing_s": {k: round(v, 2) for k, v in T.items()}}


def main(cif, ion, out_json):
    t0 = time.time(); res = {"cif": os.path.abspath(cif), "ion": ion}
    try:
        res.update(run(cif, ion))
    except Exception as e:
        res.update(status="error", error=f"{type(e).__name__}: {e}")
    res["seconds"] = round(time.time() - t0, 1)
    tmp = out_json + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(tmp, out_json)
    return res


def _job(args):
    cif, ion, out_json = args
    if os.path.exists(out_json):
        return out_json, "skip"
    r = main(cif, ion, out_json)
    return out_json, f"{r['status']} {r.get('dim_path', r.get('error', ''))} {r['seconds']} s"


def batch(jobs_json, out_dir, workers=3, ion="Li"):
    from multiprocessing import Pool
    os.makedirs(out_dir, exist_ok=True)
    jobs = json.load(open(jobs_json))["jobs"]
    tasks = [(j["cif"], ion, os.path.join(out_dir, f"{j['name']}_s{j['seed']}.json")) for j in jobs]
    with Pool(workers, maxtasksperchild=10) as pool:
        for k, (o, msg) in enumerate(pool.imap_unordered(_job, tasks), 1):
            print(f"[{k}/{len(tasks)}] {os.path.basename(o)}: {msg}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--batch":
        batch(sys.argv[2], sys.argv[3], workers=int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    else:
        r = main(sys.argv[1], sys.argv[2], sys.argv[3])
        print(r["status"], r.get("dim_path"), r.get("n_unique_paths"), r["seconds"], "s", r.get("error", ""))
