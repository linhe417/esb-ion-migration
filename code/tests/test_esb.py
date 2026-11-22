"""Regression tests: the package must reproduce the values used in the paper.

Run: python -m pytest tests   (or: python tests/test_esb.py)
"""
import hashlib
import math
from pathlib import Path

from pymatgen.core import Structure

from esb.neb import esb_neb
from esb.structure import esb_structure

HERE = Path(__file__).resolve().parent
PKG = HERE.parent/'esb'

# SHA-256 recorded in spec/ESB_spec_v1.0_zh.md when specification v1.0 was frozen (2026-11-12)
SPEC_HASHES = {'core.py': '1c8e8da7fa9279db70ef40e1905ffe88878ae82fcd569ee2b848e896291959f0',            # src/c2_fast.py
               'fast_oxi_guess.py': 'a535edd9ae038e65246b2236020337563ddc907430893075578c23bd97477887'}  # src/fast_oxi_guess.py

# structure-level ESB_3D, electrostatic-only and hop-length thresholds stored by the analysis code
# (experiments/paper_checks17/struct/<icsd>.json; UMA-relaxed structures of Ref. [12], Appendix B.2)
STRUCTURES = {'39248': ('Na', 0.12334206168991724, 0.009532855103383496, 4.726030771354875, 49, 49),
              '47111': ('K', 0.07638040266828469, 6.231014685170624e-05, 4.151666498941015, 121, 68),
              '45799': ('Li', -0.004009503416142715, -0.011143010723677627, 4.805046004643595, 34, 34)}


def test_spec_hashes():
    for f, h in SPEC_HASHES.items():
        assert hashlib.sha256((PKG/f).read_bytes()).hexdigest() == h, f


def test_structures():
    for icsd, (ion, e3, ec3, hop3, npairs, nuniq) in STRUCTURES.items():
        hops, s = esb_structure(Structure.from_file(str(HERE/'data'/f'icsd_{icsd}.cif')), ion)
        assert (s['n_hops'], s['n_unique_hops']) == (npairs, nuniq), icsd
        for a, b in [(s['esb_3d'], e3), (s['esb_electrostatic_only_3d'], ec3), (s['hop_length_3d'], hop3)]:
            assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), (icsd, a, b)


def test_worked_example():
    """Fig. 2 of the paper: Li vacancy hop in Li6BeZrF12 (ICSD 18004, UMA-NEB path 51), Delta E_ES = 0.104."""
    r = esb_neb(Structure.from_file(str(HERE/'data/icsd_18004_path51_image0.vasp')),
                Structure.from_file(str(HERE/'data/icsd_18004_path51_image6.vasp')), 'Li')
    assert math.isclose(r['hop_length'], 3.069377748753583, rel_tol=1e-9)
    assert math.isclose(r['esb'], 0.10399297358840703, rel_tol=1e-9), r['esb']   # experiments/paper_checks43/uma_full_cloud.csv
    assert r['oxidation_states'] == {'Li': 1.0, 'Zr': 4.0, 'Be': 2.0, 'F': -1.0}


if __name__ == '__main__':
    test_spec_hashes(); test_structures(); test_worked_example(); print('all tests passed')
