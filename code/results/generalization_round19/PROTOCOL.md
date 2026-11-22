# Frozen external-generalization protocol (Round 19)

Date frozen: 2026-11-12, before inspecting descriptor–barrier associations.

## Question

On an independent DFT-NEB dataset, does the frozen electrostatic–steric surrogate C2 generalize better than a distance-contraction descriptor (Delta-d)? This round tests Li vacancy hops only; it does not establish cross-ion generalization.

## External cohort

- LiTraj `nebDFT2k`, version downloaded from the official AIRI repository link.
- Expected 1,681 PBE climbing-image NEB paths with official train/validation/test labels.
- Units of resampling are Materials Project `material_id` groups, not individual paths.
- All valid paths are retained. Failures and exclusion reasons are reported; no label-based exclusions.

## Frozen inputs and leakage boundary

Screening descriptors may use only the first and last equilibrium frames of each DFT-relaxed trajectory, species, cell, and the known migrating Li. No intermediate image coordinate or energy enters C2 or the primary Delta-d descriptors. Intermediate DFT-NEB images are used only for the target barrier and one explicitly labelled transition-state upper-information diagnostic.

The moving Li is identified as the Li atom with the largest minimum-image endpoint displacement. To reproduce the frozen endpoint-only implementation, that atom is removed and the first endpoint frame supplies the static host for C2 and both screening Delta-d variants; all other atoms, including other Li, remain. The final frame supplies the destination of the moving Li. The DFT-TS diagnostic alone uses each relaxed image's host coordinates.

## Frozen descriptor definitions

All searches use 11 interior slices. Each slice contains the center and 12 angular points at radii 0.1, 0.2, ..., 1.5 Angstrom (181 points). To reproduce Round 15 exactly, the transverse basis uses the frozen Cartesian reference rule: cross the hop direction with x unless their absolute dot product is at least 0.9, otherwise use y.

Endpoint element reference distances are the pooled mean of neighbors around the start and destination mobile-ion positions in the static first-frame host, inside the published Saravanan/Mo S5 Li cutoffs. Elements without a finite cutoff contribute neither descriptor. A path is invalid if no supported reference element exists.

1. **C2**: the already frozen Round-15 score with `rho=1.5 Angstrom`, `lambda=0.1`, endpoint-mean reference distances, formal mobile-ion charge +1, screened Coulomb term `q_i q_j erfc(r/rho)/r`, quadratic positive steric contraction, independent transverse minimization per slice, and maximum slice minimum minus the mean endpoint joint energy. External oxidation states are assigned once per material from neutral integer formal states without using barriers; assignment status is retained.
2. **Delta-d-grid (primary fair comparator)**: on exactly the same points, minimize at every slice the maximum element-wise positive contraction `max_e(max(0, d_eq,e - nearest_distance_e))`; take the maximum across slices. This equalizes geometry, endpoints, and search budget with C2.
3. **Delta-d-linear (secondary frozen legacy comparator)**: reproduce the Round-14 straight-line definition on 21 evenly spaced points including the endpoints; take the maximum contraction.
4. **Delta-d-DFT-TS (information-advantaged diagnostic)**: evaluate the contraction field on the DFT-relaxed NEB images and take the maximum. This is not a screening competitor because it sees transition-state geometry.
5. **Delta-d-author-TS (replication diagnostic, added before computing this variant)**: reproduce the Round-14 author-style construction: choose the maximum-energy DFT image for the migrating-ion coordinate, evaluate it against the linearly interpolated endpoint framework, and use endpoint-specific relaxed reference distances. It also sees the transition state and cannot decide the screening comparison.

## Primary outcomes

Direction is fixed a priori: larger descriptor means larger barrier. Report:

- Spearman correlation with the DFT barrier on all paths and separately on official train/validation/test subsets.
- Macro average precision at the pre-existing Li threshold 0.5 eV, defined as the mean of AP for low-barrier and high-barrier classes (the low-barrier score is the negative descriptor).
- Paired differences C2 minus each primary Delta-d comparator with 95% material-group bootstrap intervals (2,000 resamples, fixed seed 191112).
- Per-material rank performance for materials having at least five paths, summarized by an unweighted median and bootstrap interval.

## Generalization analyses

- **Official split**: no parameter is fit for rank/AP results; report every split.
- **Unseen-material split**: deterministic hash split of material IDs (70/15/15), ensuring no material overlap. Single-feature isotonic calibration is fit on train only and assessed by MAE on validation/test. If isotonic degenerates, use an increasing linear regression fixed from train.
- **Chemical-system transfer**: report per-chemsys metrics for groups with at least 20 paths and both barrier classes; summarize macro across groups. No group-specific tuning.

## Decision rule

C2 is called the stronger external generalizer only if, on the independent official test subset, it has both (a) higher Spearman correlation and (b) higher macro AP than Delta-d-grid, and the material-group bootstrap interval for at least one difference excludes zero while the other difference is non-negative. Otherwise the conclusion is tie/inconclusive or Delta-d stronger. Delta-d-DFT-TS cannot decide the screening comparison.

## Robustness and audit

- Check frame/cell/species consistency, target reconstruction from image energies when available, missingness, descriptor finiteness, and material overlap between splits.
- Verify rigid translation, endpoint reversal, atom permutation, and joint rigid rotation of the already-constructed physical grid/structure on fixed examples. The finite 30-degree grid's orientation rule itself is retained exactly from Round 15 rather than silently improved here.
- Store the archive SHA-256, code/protocol hashes, complete path-level table, exclusions, and bootstrap draws/summary.
- No descriptor parameter, oxidation-state choice, threshold, or subset will be changed after examining performance. Any later sensitivity is labelled post hoc.
