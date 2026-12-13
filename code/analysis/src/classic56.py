"""Round 56: ESB v1.0 on classic solid electrolytes from COD (descriptive; protocol: code/protocols/classic56/protocol.md).
  /home/user/jctc_venv/bin/python -I -W ignore code/analysis/src/classic56.py run
  /home/user/jctc_venv/bin/python -I -W ignore code/analysis/src/classic56.py figure
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifParser
from pymatgen.transformations.standard_transformations import OrderDisorderedStructureTransformation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'code'))
from esb.structure import esb_structure
from esb.oxidation import oxidation_dict, ANIONS

COD = ROOT/'data/external/cod'; OUT = ROOT/'code/results/classic56'
USM = ROOT/'code/results/discover33/usm_validation.csv'

# key, label, formula, COD id, target content of the ordered cell (None = ordered as given), use primitive cell, note
MATERIALS = [
    ('LGPS', 'Li$_{10}$GeP$_2$S$_{12}$', 'Li10GeP2S12', 7215190, 'Li20Ge2P4S24', False, ''),
    ('LLZO', 'Li$_7$La$_3$Zr$_2$O$_{12}$', 'Li7La3Zr2O12', 7206766, 'Li28La12Zr8O48', True,
     'Li1/Al1 moved to 24d (3/8,0,1/4); Al dropped'),
    ('LPS', '$\\beta$-Li$_3$PS$_4$', 'Li3PS4', 2312352, 'Li12P4S16', False, ''),
    ('LIC', 'Li$_3$InCl$_6$', 'Li3InCl6', 1521898, 'Li6In2Cl12', False, ''),
    ('LGeP', 'LiGe$_2$(PO$_4$)$_3$', 'LiGe2(PO4)3', 1008510, None, True, ''),
    ('Li3N', 'Li$_3$N', 'Li3N', 1544904, None, False, ''),
    ('LPS7', 'Li$_7$P$_3$S$_{11}$', 'Li7P3S11', 1570311, None, False, ''),
    ('LGS', 'Li$_4$GeS$_4$', 'Li4GeS4', 1526544, 'Li16Ge4S16', False, ''),
    ('LSO', 'Li$_4$SiO$_4$', 'Li4SiO4', 4124128, None, True, ''),
]
DROPPED = [('Li6PS5Cl', 'no COD entry'), ('Li6PS5Br', 'no COD entry'), ('Li3YCl6', 'no COD entry with this composition'),
           ('Li3ErCl6', 'no COD entry'), ('Li3ScCl6', 'no COD entry'), ('Li2ZrCl6', 'no COD entry'),
           ('Li3SbS4', 'no COD entry with this composition')]


def read(key, cid):
    p = COD/f'{cid}.cif'
    if key == 'LLZO':   # COD 7206766 puts Li1/Al1 on (1/8,0,1/4), equivalent to La (24c); the tetrahedral Li site is 24d
        txt = p.read_text().replace('Li1 0.12500 0.00000 0.25000', 'Li1 0.37500 0.00000 0.25000') \
                           .replace('Al1 0.12500 0.00000 0.25000', 'Al1 0.37500 0.00000 0.25000')
        return CifParser.from_str(txt, occupancy_tolerance=1.05).parse_structures(primitive=False)[0]
    return CifParser(str(p), occupancy_tolerance=1.05).parse_structures(primitive=False)[0]


def set_counts(s, target):
    """Drop elements absent from target; give each partially occupied site group an integer count (largest remainder)."""
    tgt = Composition(target)
    s = s.copy()
    for i, site in enumerate(s):
        sp = {k: v for k, v in site.species.items() if k.symbol in {e.symbol for e in tgt}}
        s.replace(i, sp, properties=site.properties) if sp else None
    if s.composition.num_atoms == tgt.num_atoms and s.is_ordered:
        return s
    for el in tgt:
        groups = {}
        for i, site in enumerate(s):
            o = site.species.get(el, 0.0)
            if o > 0:
                groups.setdefault((round(o, 3), tuple(sorted((str(k), round(v, 3)) for k, v in site.species.items()))), []).append(i)
        n = int(round(tgt[el]))
        w = np.array([len(g)*k[0] for k, g in groups.items()]); raw = w/w.sum()*n
        cnt = np.floor(raw).astype(int); cnt[np.argsort(-(raw - cnt))[:n - cnt.sum()]] += 1
        for (k, g), c in zip(groups.items(), cnt):
            for i in g:
                sp = dict(s[i].species); sp[el] = 0.0; sp = {a: b for a, b in sp.items() if b > 0}; sp[el] = c/len(g)
                sp = {a: b for a, b in sp.items() if b > 1e-12} or {el: 1e-12}
                tot = sum(sp.values())
                if tot > 1 + 1e-9:   # mixed site (Ge/P): keep the other species' share
                    other = {a: b/(tot - c/len(g))*(1 - c/len(g)) for a, b in sp.items() if a.symbol != el.symbol}
                    sp = {**other, el: c/len(g)}
                s.replace(i, sp, properties=s[i].properties)
    s.remove_sites([i for i, site in enumerate(s) if sum(v for v in site.species.values()) < 1e-9])
    return s


def ewald_swap(s, ox, starts=20, seed=56):
    """Order Li over its partially occupied sites (all other sites full) by Ewald energy: pair matrix of the fully
    occupied cell, then greedy single swaps from random starts; the lowest-energy configuration is kept."""
    from pymatgen.analysis.ewald import EwaldSummation
    full = Structure(s.lattice, [list(x.species.keys())[0].symbol for x in s], s.frac_coords)
    part = np.array([not x.is_ordered for x in s])
    n = int(round(sum(x.species.num_atoms for x, p in zip(s, part) if p)))
    full.add_oxidation_state_by_element(ox)
    M = EwaldSummation(full, compute_forces=False).total_energy_matrix
    P = np.where(part)[0]; F = np.where(~part)[0]
    h = 2*M[np.ix_(P, F)].sum(1) + np.diag(M)[P]; J = M[np.ix_(P, P)].copy(); np.fill_diagonal(J, 0); J = 2*J
    rng = np.random.default_rng(seed); best = (np.inf, None)
    for _ in range(starts):
        occ = np.zeros(len(P), bool); occ[rng.choice(len(P), n, replace=False)] = True
        while True:
            f = h + J[:, occ].sum(1)          # energy change of adding site k (counting its interaction with occupied)
            on, off = np.where(occ)[0], np.where(~occ)[0]
            d = (f[off][None, :] - f[on][:, None]) - J[np.ix_(on, off)]
            i, j = np.unravel_index(np.argmin(d), d.shape)
            if d[i, j] >= -1e-9: break
            occ[on[i]] = False; occ[off[j]] = True
        e = (h*occ).sum() + 0.5*occ @ J @ occ
        if e < best[0]: best = (e, occ.copy())
    keep = set(F.tolist()) | set(P[best[1]].tolist())
    return Structure(s.lattice, [full[i].specie.symbol for i in sorted(keep)], s.frac_coords[sorted(keep)])


def order(s, target, prim, swap=False):
    if prim:
        s = s.get_primitive_structure()
    if target is not None:
        s = set_counts(s, target)
    if s.is_ordered:
        return s, 'as given'
    ox = oxidation_dict(Composition(s.composition.reduced_formula))
    if swap:
        return ewald_swap(s, ox), 'Ewald (swap descent)'
    s.add_oxidation_state_by_element(ox)
    t = OrderDisorderedStructureTransformation(algo=OrderDisorderedStructureTransformation.ALGO_FAST)
    o = t.apply_transformation(s, return_ranked_list=1)[0]['structure']
    o.remove_oxidation_states()
    return o, 'Ewald (fast)'


def checks(s):
    el = np.array([x.specie.symbol for x in s]); D = s.distance_matrix; np.fill_diagonal(D, 99)
    li = el == 'Li'; an = np.isin(el, list(ANIONS))
    return float(D[np.ix_(li, li)].min()) if li.sum() > 1 else np.nan, float(D[np.ix_(~an, an)].min())


def exp_ea():
    D = pd.read_csv(USM, usecols=['composition', 'Arrhenius Barrier (eV)', 'doi_normalized'])
    D['rf'] = [Composition(c).reduced_formula for c in D.composition]
    return D


def run():
    OUT.mkdir(parents=True, exist_ok=True); U = exp_ea(); rows = []
    for key, lab, f, cid, tgt, prim, note in MATERIALS:
        s0 = read(key, cid); s, how = order(s0, tgt, prim, swap=(key == 'LLZO'))
        s.to(filename=str(OUT/f'{key}_ordered.cif'))
        dli, dca = checks(s)
        hops, sm = esb_structure(s, 'Li')
        u = U[U.rf == Composition(f).reduced_formula]
        rows.append({'key': key, 'label': lab, 'formula': f, 'cod': cid, 'sg_cod': s0.get_space_group_info()[0],
                     'n_atoms': len(s), 'ordering': how, 'note': note, 'min_LiLi': round(dli, 3), 'min_cat_an': round(dca, 3),
                     'flag': ('Li-Li<2A ' if dli < 2 else '') + ('cat-an<1.5A' if dca < 1.5 else ''),
                     'esb_3d': sm['esb_3d'], 'esb_es_3d': sm['esb_electrostatic_only_3d'], 'hop_3d': sm['hop_length_3d'],
                     'esb_min_hop': min(h['esb'] for h in hops), 'n_unique_hops': sm['n_unique_hops'],
                     'Ea_exp': float(u['Arrhenius Barrier (eV)'].median()), 'n_exp': int(u['Arrhenius Barrier (eV)'].notna().sum()),
                     'exp_doi': '; '.join(sorted(set(u.doi_normalized.dropna().astype(str))))})
        print(rows[-1]['key'], len(s), how, rows[-1]['flag'], round(sm['esb_3d'], 3), rows[-1]['Ea_exp'], flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT/'classic56.csv', index=False)
    ok = R.dropna(subset=['esb_3d', 'Ea_exp'])
    from scipy.stats import spearmanr
    rng = np.random.default_rng(56); bs = []
    for _ in range(2000):
        b = ok.sample(len(ok), replace=True, random_state=int(rng.integers(1e9)))
        if b.esb_3d.nunique() > 1 and b.Ea_exp.nunique() > 1: bs.append(spearmanr(b.esb_3d, b.Ea_exp)[0])
    res = {'n': len(ok), 'spearman': float(spearmanr(ok.esb_3d, ok.Ea_exp)[0]), 'ci95': [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
           'spearman_hop3d': float(spearmanr(ok.hop_3d, ok.Ea_exp)[0]), 'spearman_es3d': float(spearmanr(ok.esb_es_3d, ok.Ea_exp)[0]),
           'dropped': DROPPED}
    (OUT/'results.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run}[sys.argv[1]]()
