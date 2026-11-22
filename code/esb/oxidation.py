"""Formal oxidation states (Algorithm 1, step 1).

The first (most probable) charge-balanced assignment of pymatgen's Composition.oxi_state_guesses(), computed with the
exact dynamic-programming re-implementation in esb.fast_oxi_guess; if no balanced assignment exists, every element
takes its most common oxidation state. This follows the oxidation step of the distance-contraction code of
Saravanan et al. (github.com/Rama-MSE-UMD/Distance-contraction-descriptor, MIT licence).
"""
from pymatgen.core import Lattice, Structure
from pymatgen.core.periodic_table import Element

from .fast_oxi_guess import first_guess

ANIONS = frozenset({'O', 'S', 'Se', 'Te', 'N', 'F', 'Cl', 'Br', 'I'})
Q_ION = {'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Mg': 2.0}
MOST_COMMON_OXI = {el.symbol: (el.common_oxidation_states[0] if el.common_oxidation_states else None) for el in Element}


def oxidation_dict(comp):
    """{element symbol: formal oxidation state} for a pymatgen Composition."""
    els = [e.symbol for e in comp.elements]
    s = Structure(Lattice.cubic(10.0), els, [[(i + 0.5)/len(els)]*3 for i in range(len(els))])
    guess = first_guess(comp) or {e.symbol: 0 for e in comp}
    s.add_oxidation_state_by_element(guess)
    if not len({x.oxi_state for x in s.species}) > 1:
        s.add_oxidation_state_by_element(MOST_COMMON_OXI)
    return {site.specie.element.symbol: site.specie.oxi_state for site in s}
