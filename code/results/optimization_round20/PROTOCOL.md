# Equal-budget optimization protocol: C2 versus Delta-d (Round 20)

Frozen on 2026-11-12 before computing any Round-20 candidate performance.

## Objective and honesty boundary

Optimize the C2 and Delta-d descriptor families as strongly and fairly as possible under the same endpoint-only structural input and the same candidate-count budget, then compare on material-disjoint LiTraj DFT barriers.

Round 19 already exposed aggregate performance of the frozen baseline variants on the official test split. Therefore this is a test-label-free optimization and locked confirmation, but not a pristine first-look blind test. No Round-20 candidate metric has been computed at protocol freeze.

## Cohort and leakage boundary

- LiTraj `nebDFT2k`: 1,681 Li vacancy hops, 867 materials, official material-disjoint train/val/test split.
- Reuse the audited Round-19 moving-ion identification, endpoint-only static host, neutral-parent oxidation assignment, S5 Li neighbor cutoffs, and official `em_dft` labels.
- Candidate descriptors use only first/last equilibrium frames. No intermediate NEB image, energy, `em_bvse`, or target barrier enters feature generation.
- Primary comparison uses common complete cases with valid C2 oxidation assignment.

## Shared geometry

- 11 interior slices.
- Per slice: center plus 12 angles at radii 0.1 to 1.5 Angstrom, 181 points.
- Same frozen Cartesian transverse basis rule as Round 15.
- Same three path aggregation rules for both families:
  1. `straight`: center point on each slice;
  2. `independent`: independent minimum on every slice, followed by the maximum over slices;
  3. `connected`: exact layered minimax dynamic program; adjacent transverse offsets and both endpoint connections must be within 0.6 Angstrom.

## Exactly matched optimization budgets

Each family has exactly **108** pre-enumerated candidates.

### C2 candidates: 2 x 3 x 2 x 3 x 3 = 108

- reference distance: pooled endpoint-neighbor mean; mean of endpoint species-nearest distances;
- screened Coulomb length `rho`: 1.0, 1.5, 2.5 Angstrom;
- steric contraction exponent `p`: 1 or 2;
- steric coefficient `lambda`: 0.03, 0.1, 0.3;
- path rule: straight, independent, connected.

Formal charges are fixed. Only positive-formal-charge host atoms enter the Coulomb term; this removes the old fixed-anion-list pathology without using labels. The mobile Li charge is +1. Steric terms sum across all supported host atoms.

### Delta-d candidates: 3 x 3 x 4 x 3 = 108

- neighbor cutoff scale: 0.85, 1.0, 1.15 times the published S5 cutoff;
- reference distance: pooled endpoint-neighbor mean; pooled median; mean of endpoint species-nearest distances;
- contraction aggregation across chemical species: maximum; root-mean-square; mean; mean of the two largest species contractions (one species falls back to itself);
- path rule: straight, independent, connected.

All contractions are positive parts `max(0, d_eq - d_nearest)`. No charge or target-derived element weight is added to Delta-d.

## Selection and final evaluation

1. Compute candidate scores without labels.
2. On official **validation** only, calculate Spearman correlation and macro average precision at the pre-existing 0.5 eV threshold.
3. Candidate selection score is fixed as `(Spearman + macro_AP/100) / 2`. Select one candidate per family. Ties are broken by higher Spearman, then lexicographic candidate name.
4. Report the selected candidates on train, validation, and official test without reselection.
5. Fit increasing isotonic calibration on official train only and report MAE on validation/test.
6. Primary paired uncertainty: 5,000 material-group bootstrap resamples on official test for C2 minus Delta-d differences in Spearman, macro AP, and calibrated MAE.

## Decision rule

- `C2 stronger`: C2 is numerically no worse on all three official-test metrics and at least one 95% material-bootstrap interval excludes zero in C2's favor.
- `Delta-d stronger`: symmetric rule for Delta-d.
- Otherwise: mixed/inconclusive.

The all-data metric is descriptive only and cannot override official-test inference.

## Secondary analyses

- Material-equal within-material Spearman for materials with at least five paths.
- Candidate stability: ranks of the selected configurations on train and validation; top-10 overlap.
- Compare optimized candidates to frozen Round-19 C2 and Delta-d-grid.
- Report computation time and candidate missingness.
- Sensitivity excluding paths with moving-Li displacement ratio below 1.5 is post hoc and cannot change the primary verdict.

## Audit

- Assert 108 unique candidates per family, material-disjoint splits, finite features, exact connected-path solver against brute force on small random layered graphs, translation/permutation/reversal checks, and deterministic recomputation.
- Store protocol/code/data hashes, full candidate feature matrix, selection table, predictions, and bootstrap draws.
- No grid expansion, candidate removal, metric change, or extra tuning after performance is inspected.

## Post-hoc robustness amendment

Added only after the locked official-test result was seen to be borderline significant. A deterministic five-fold nested material cross-validation will repeat candidate selection inside every outer fold, calibrate on inner-training materials, and predict untouched outer materials. It is explicitly secondary, cannot alter the primary verdict, and is used because the baseline official-test aggregates had already been observed before Round 20.
