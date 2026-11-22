# Paper item → script → result files

Scripts are in `analysis/src/` (run from the project root, as in each script's docstring); results in `results/<folder>/`;
pre-registration protocols in `protocols/<folder>/`. The paper itself is built by `analysis/paper/build_paper.py`
(+ `v4_parts.py`, `v41_parts.py`, `v42_parts.py`, `v43_parts.py`, `v44_parts.py`), which reads only result files.
Appendix E of the paper (Tables E1, E2) lists the sample size of every analysis and, for every quantity, how it is computed and by which script.

| Paper item | Script(s) | Result folder(s) |
|---|---|---|
| §2, Table 1, Appendix D (data counts, checksums) | uma_neb_inventory.py, litraj20.py, em22_run.py, screen21_run.py, kahle_extract.py, physical_integer_repair.py, obelix44.py; checked by paper/v42_parts.py | uma_neb, surrogate15, litraj20, em22, screen21, kahle_c2, paper_factors_round7_clean, usm_md34, obelix44 |
| §3.2, Algorithm 1 (ESB v1.0) | c2_fast.py (= esb/core.py), fast_oxi_guess.py | esb_spec |
| §3.2 numerical checks (grid, periodic images, orientation) | c2_fast_validate.py, paper_checks43_cloud.py, twoscale38.py | paper_checks43, twoscale38 |
| Fig. 2 (worked example) | paper/v41_parts.py (fig_algo), novel26.py (uma_geom) | — |
| §4.1, Tables 2–5, Figs 3–4 | surrogate_round15.py, dd_free_run.py / dd_free_eval.py, paper_checks17_a_eval.py, paper_checks17_bcd.py, coulomb_round14.py; v1.0 re-check paper_checks43.py | surrogate15, dd_free14, paper_checks17, coulomb14, paper_checks43 |
| §4.2, Table 6, Fig. 5a,c (LiTraj) | litraj20.py | litraj20 |
| §4.3, Table 7, Fig. 5b (literature set) | em22_run.py, em22.py | em22 |
| §4.4, Tables 8–11, Fig. 6 | transfer_round13.py, coulomb_round14.py, neighbour23.py, accumulation24.py | transfer_desc, coulomb14, neighbour23, accumulation24 |
| §4.5–4.6, Table 12, Appendix C | components25.py | components25 |
| §4.7, Table 13 (BVEL13k screen) | screen21_run.py, screen21_eval.py | screen21 |
| §5, Tables 14–17 | components25.py, esb_ablation.py | components25, esb_ablation |
| §6.1, Table 18, Fig. 7, Appendix B.5 | theory51.py, theory51b.py | theory51 |
| §6.2, Table 19 | (benchmark run recorded in README of the folder) | speed_bench |
| §6.3, Table 20 | activeneb50.py, activeneb50b.py | activeneb50 |
| §6.4, Table 21, Appendix B.6 | coop36.py, delta49.py, twoscale38.py, underest42.py, barrier43.py, obelix44.py, bvwithin47.py, bottleneck48.py; Li–Li audit | coop36, delta49, twoscale38, underest42, barrier43, obelix44, bvwithin47, bottleneck48, audit_lili.csv |
| Appendix B.1 | combo18.py | combo18 |
| Appendix B.2 | s4_struct_run.py, paper_checks17_a_eval.py | paper_checks17 |
| Appendix B.3 | kahle_extract.py, kahle_c2_run.py, kahle_c2_eval.py | kahle_c2 |
| Appendix B.4 | neighbour23.py | neighbour23 |

Rounds not reported in the paper (earlier factor mining, molecular dynamics, halide disorder, relaxation tests, etc.)
are included in `analysis/src/` and `results/` for completeness; their protocols state their outcome.

## Additions of 2026-11-20 (npj-format manuscript)
- `protocols/bvsepath52/` — registered comparison of ESB with the NEB-free bond-valence path barrier (BVSE-path); results appended.
- `analysis/src/bvse_point.py`, `bvsepath52.py`, `bvsepath52_check.py` — point-wise BVSE energy (checked against BVlain 0.25.1 to 5e-13 eV) and the comparison; `results/bvsepath52/`.
- `analysis/src/alcurves53.py`, `results/alcurves53/` — display-only replay of the round-50/50b active-learning simulation (reproduces every registered count).
- `analysis/paper_npj/` — build of the npj-format manuscript and Supplementary Information (`build_npj.py`), figures (`figs_npj.py`), text and references.
