# Round 56: classic solid electrolytes from COD — descriptive case study

Written 2026-12-13, before any structure was downloaded or any ESB value computed.

## Status
Descriptive. No hypothesis is tested and no verdict is drawn. The aim is to show readers what ESB v1.0 returns on
well-known solid electrolytes from an open structure database, and where it fails. n is small; any correlation is reported
with a bootstrap interval and is not a confirmatory result.

## Materials (fixed list; Li conductors with an experimental Arrhenius barrier in USMNet, `code/results/discover33/usm_validation.csv`)
| key | formula | target space group | USMNet rows |
|---|---|---|---|
| LGPS | Li10GeP2S12 | P4_2/nmc (137) | 1 |
| LLZO | Li7La3Zr2O12 | Ia-3d (230); else I4_1/acd (142) | 1 |
| LPS | Li3PS4 | Pnma (62) | 1 |
| LPSCl | Li6PS5Cl | F-43m (216) | 4 |
| LPSBr | Li6PS5Br | F-43m (216) | 9 |
| LIC | Li3InCl6 | C2/m (12) | 1 |
| LYC | Li3YCl6 | P-3m1 (164) | 1 |
| LEC | Li3ErCl6 | P-3m1 (164) | 2 |
| LScC | Li3ScCl6 | C2/m (12) | 1 |
| LZC | Li2ZrCl6 | P-3m1 (164) | 2 |
| LGeP | LiGe2(PO4)3 | R-3c (167) | 1 |
| Li3N | Li3N | P6/mmm (191) | 1 |
| LPS7 | Li7P3S11 | P-1 (2) | 1 |
| LGS | Li4GeS4 | Pnma (62) | 1 |
| LSO | Li4SiO4 | P2_1/m (11) | 1 |
| LSbS | Li3SbS4 | any | 1 |
Experimental barrier = median of the USMNet rows with the same reduced formula.

## Structure selection (COD, www.crystallography.net, JSON API by formula)
1. Keep entries with the target space group (for LSbS: any), measured at or near ambient temperature when stated.
2. Among those, take the lowest R1 (`Robs`); ties and missing R by lowest COD id.
3. If no entry fits, the material is dropped and listed as dropped.

## Ordering
Partially occupied or mixed sites are ordered with pymatgen `OrderDisorderedStructureTransformation`
(Ewald ranking, smallest supercell up to 4x the conventional cell, best by Ewald energy, oxidation states from `esb.oxidation`).
Li with sum occupancy below 1 on a site is ordered the same way (Li vacancies). Fully ordered entries are used as is.
Every ordered cell is checked for Li-Li < 2.0 A and cation-anion contacts < 1.5 A; such cases are flagged, not removed.
If ordering fails or exceeds 400 atoms, the material is reported as not computable.

## Computation
`esb.structure.esb_structure(s, 'Li')` with ESB v1.0 defaults (l = 1.5 A, lambda = 0.1, max hop 7 A). Record esb_3d,
electrostatic-only 3D, hop-length 3D, the smallest single hop ESB, and the number of unique hops.

## Reported
Table of all materials (COD id, space group, ordering, flags, ESB_3D, experimental Ea); a scatter of ESB_3D vs Ea with
labels; Spearman rho with a 2,000-sample bootstrap 95% interval (descriptive). Failures are discussed by name.

## Deviations (recorded before ESB was computed)
- Seven materials have no usable COD entry and were dropped (Li6PS5Cl, Li6PS5Br, Li3YCl6, Li3ErCl6, Li3ScCl6, Li2ZrCl6, Li3SbS4).
- LLZO: the only COD entry (7206766, 4 K neutron) places Li1/Al1 on (1/8,0,1/4), which is equivalent to the La 24c site;
  Li1/Al1 were moved to 24d (3/8,0,1/4) and Al dropped. pymatgen's fast Ewald ordering did not finish in 15 min on the
  128-site primitive cell; LLZO was ordered by greedy swap descent on the same Ewald pair matrix (20 random starts).
- beta-Li3PS4: COD 1570310 (637 K) excluded by the temperature rule; 2312352 used.

## Results (2026-12-13)
`code/results/classic56/classic56.csv`, `results.json`. n = 9. Spearman rho(ESB_3D, experimental Ea) = 0.08
[-0.68, 0.76]; hop length at threshold -0.18; electrostatic-only 0.47. Fast conductors (Li7P3S11, LGPS, Li3N, LLZO)
have ESB_3D <= 0.031, but so do the poor conductors beta-Li3PS4, Li4GeS4 and Li4SiO4 (Ea 0.49-0.55 eV). The two highest
ESB_3D values (LiGe2(PO4)3 0.223, Li3InCl6 0.160) come from structures without any Li-Li pair below 5.8 A, where ESB can
only score long site-to-site hops. LLZO's ordered cell has Li-Li 1.64 A (flagged).

## Use
Not added to the manuscript (decision 2026-12-13): cross-family experimental activation energy is outside the
single-hop ranking task ESB is built for, which the manuscript already states (USMNet section). Figure script kept at
`code/analysis/paper_npj/fig_jctc_classic.py`.
