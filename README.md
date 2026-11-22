# ESB — an NEB-free electrostatic–steric barrier for ranking solid-state ion migration

Private working repository for the manuscript *An NEB-free electrostatic–steric barrier ranks ion migration paths in
inorganic solids* (Linhe Zheng; in preparation for npj Computational Materials). Not yet public; do not redistribute.

| Folder | Content |
|---|---|
| `paper/npj/` | Submission-format manuscript and Supplementary Information (`manuscript.pdf`, `supplementary.pdf`), with the build scripts (`build_npj.py`, `figs_npj.py`, `text_npj.py`, `refs_npj.py`) and figures |
| `paper/full_report_v4.4/` | Full technical report (33 pages, version 4.4) with every analysis and Appendix E (how each quantity is computed, sample sizes) |
| `code/` | Reference implementation of ESB v1.0 (`esb/`, command-line tool, tests), frozen specification (`spec/`), all dated pre-registration protocols (`protocols/`), analysis scripts (`analysis/`) and result tables (`results/`). See `code/README.md` and `code/MANIFEST.md` (paper item → script → result folder) |
| `docs/submission/` | Cover letters, short abstract, checklists against the supervisor's requirements and the npj guidelines, pre-registration bundle |

## Quick start

```bash
cd code && pip install .
esb structure my_structure.cif --ion Li          # every hop up to 7 Å and the structure-level ΔE_ES,3D
```

## Data

All input data are public and are **not** redistributed here, except the first-neighbour cut-off tables in
`code/esb/data/S5_*.csv` (see `THIRD_PARTY_NOTICES.md`). Sources, versions, licences and SHA-256 checksums are listed in
Table 1 and Appendix D of the full report.

## Citation

To be added after publication.
