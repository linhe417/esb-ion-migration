"""ESB for one hop given the initial and final images of an NEB calculation (Algorithm 1, NEB branch of steps 2-3).

The migrating ion is the atom of the mobile species that moves furthest (minimum image) between the two images; the
framework is the initial image without it. Formal charges come from the composition of the initial image with the
vacancy filled (one more mobile ion), i.e. the composition of the pristine supercell, as in the paper.
"""
import numpy as np

from .core import c2_path
from .cutoffs import cutoffs
from .oxidation import ANIONS, Q_ION, oxidation_dict
from .structure import _cloud


def esb_neb(initial, final, ion='Li', composition=None):
    """initial, final: pymatgen Structures with the same atoms in the same order (fractional coordinates).
    composition: optional pymatgen Composition for the charge assignment (default: initial + one mobile ion)."""
    if len(initial) != len(final):
        raise ValueError('initial and final images must contain the same atoms in the same order')
    sp = np.array([x.specie.symbol for x in initial])
    if list(sp) != [x.specie.symbol for x in final]:
        raise ValueError('species order differs between the images')
    M = initial.lattice.matrix; f0 = initial.frac_coords; df = final.frac_coords - f0; df -= np.round(df)
    cand = np.where(sp == ion)[0]
    if not len(cand):
        raise ValueError(f'no {ion} in the images')
    k = int(cand[np.argmax(np.linalg.norm(df[cand] @ M, axis=1))])
    x0 = f0[k] @ M; x1 = (f0[k] + df[k]) @ M; L = float(np.linalg.norm(x1 - x0))
    if composition is None:
        composition = initial.composition + {ion: 1}
    ox = oxidation_dict(composition)
    fw = initial.copy(); fw.remove_sites([k])
    el = np.array([x.specie.symbol for x in fw]); q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANIONS for e in el])
    cloud, _, _, elc, qc, catc = _cloud(fw, el, q, cat, 0.5*L + 1.5 + 6.5 + 1.0)
    esb, ec, L = c2_path(cloud, elc, qc, catc, x0, x1, Q_ION[ion], cutoffs(ion), return_ec=True)
    return {'ion': ion, 'migrating_atom': k, 'hop_length': L, 'esb': esb, 'esb_electrostatic_only': ec, 'oxidation_states': ox}
