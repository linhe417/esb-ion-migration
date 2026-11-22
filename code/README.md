# ESB — NEB-free electrostatic–steric barrier (v1.0)

Reference implementation, specification, pre-registration protocols, analysis code and result tables for

> L. Zheng, *Beyond maximum contraction: an NEB-free electrostatic–steric barrier for screening solid-state ion
> migration* (preprint, 2026). [DOI to be added]

ESB ranks vacancy hops of Li, Na, K or Mg from the crystal structure and formal charges only. For every hop it
moves a probe ion through the frozen framework and evaluates

E(x) = q_m Σ_cations q_j erfc(r_j/ℓ)/r_j + λ Σ_j max(0, d_eq,j − r_j)²,  ℓ = 1.5 Å, λ = 0.1,

on 7 cross-sections × 81 points; ΔE_ES = max over cross-sections of the plane minimum − mean of the two end sites.
The structure-level ΔE_ES,3D is the smallest barrier at which the hops percolate in three dimensions. Values are in
units of e²/(4πε₀·1 Å) = 14.40 eV and are a **ranking score, not a barrier in eV**. The full algorithm is
Algorithm 1 of the paper and `spec/`.

## Install

Python ≥ 3.10 with numpy, scipy and pymatgen (tested with Python 3.12, numpy 2.5.4, scipy 1.18.1,
pymatgen 2025.6.14, spglib 2.8.0):

```
pip install .
```

## Use

```
esb structure my_structure.cif --ion Li              # all hops up to 7 Å and ΔE_ES,3D
esb structure my_structure.cif --ion Na --hops hops.csv --json
esb neb initial.vasp final.vasp --ion Li             # one hop from the end images of an NEB calculation
```

or from Python:

```python
from pymatgen.core import Structure
from esb.structure import esb_structure
hops, summary = esb_structure(Structure.from_file('my_structure.cif'), 'Li')
print(summary['esb_3d'])
```

Input structures must be ordered (integer occupancies). Ordered approximants of Li-disordered structures can contain
unphysical Li–Li contacts, which lower ΔE_ES (paper, Section 6.4); check them before ranking.

A hop takes well under a second; a structure with ~560 hops up to 7 Å takes a few seconds on one CPU core.

## Tests

```
python -m pytest tests        # or: PYTHONPATH=. python tests/test_esb.py
```

The tests check that `esb/core.py` and `esb/fast_oxi_guess.py` are byte-identical to the files hashed when the
specification was frozen, reproduce the structure-level values of three structures used in the paper, and reproduce
the worked example of Fig. 2 (Li₆BeZrF₁₂, ICSD 18004, ΔE_ES = 0.104).

## Contents

| Folder | Content |
|---|---|
| `esb/` | the package (`core.py` and `fast_oxi_guess.py` are the frozen v1.0 files) |
| `spec/` | specification v1.0: frozen Chinese original and English translation |
| `protocols/` | the dated pre-registration protocols of every analysis round, with results appended after the computation (in Chinese) |
| `analysis/src/` | all analysis scripts of the project; `analysis/paper/` builds the paper from the result tables |
| `results/` | result tables (CSV/JSON/Markdown) of every analysis round, including rounds not reported in the paper |
| `tests/` | regression tests and their input structures |

`MANIFEST.md` maps each section, table and figure of the paper to its script and result files.

## Third-party data and licences

- `esb/data/S5_*.csv`: first-neighbour cut-offs from supplementary Table S5 of R. S. Saravanan et al.,
  *Adv. Mater.* (2026) e75410, doi:10.1002/adma.75410. **[Check the licence of the supplementary information
  before public release; if redistribution is not allowed, replace these files by a download script.]**
- `results/` contains values derived from the data sets listed in Table 1 of the paper: UMA-NEB (figshare,
  CC BY 4.0), LiTraj (MIT), the literature DFT-NEB compilation of Devi et al. (Zenodo, CC BY 4.0), Kahle et al.
  (Materials Cloud, CC BY 4.0), USMNet (Apache-2.0) and OBELiX (CC BY 4.0), and descriptor values from the
  supplementary tables of Saravanan et al. (same caveat as above). These remain under their original licences.
- `tests/data/icsd_*.cif` and `tests/data/icsd_18004_path51_image*.vasp` are UMA-relaxed structures from the
  UMA-NEB figshare record (doi:10.6084/m9.figshare.32221506, CC BY 4.0).
- `analysis/src/dd_fast.py` is a port of the distance-contraction code of Saravanan et al.
  (github.com/Rama-MSE-UMD/Distance-contraction-descriptor, MIT licence; their copyright notice applies).
- Raw data sets are not included; Table 1 and Table D1 of the paper give their sources, versions and SHA-256
  checksums or Git commits. The analysis scripts expect them under `data/external/` of the project tree.

## Licence

[To be chosen by the author; MIT is suggested for the code in `esb/`, `analysis/` and `tests/`.]

## Citation

See `CITATION.cff`.
