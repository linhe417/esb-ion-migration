# Round 58: Δd at the relaxed DFT transition state on LiTraj (post hoc)

Date written: 2026-12-16, before any computation of this round.

## Motivation
In the main comparison on LiTraj (round 20), Δd is evaluated at the DFT transition-state
position of the migrating Li but in the unrelaxed host framework of the initial path, with
references from the unrelaxed end frames. A reviewer could object that this is not the
Δd of Saravanan et al., which uses the relaxed transition-state structure. LiTraj also stores
the relaxed DFT CI-NEB images (`*_relaxed.xyz`), so Δd can be evaluated in the relaxed framework.

## Status
Post hoc. ESB itself is unchanged (frozen specification, unrelaxed end points). The result is
reported whatever it is and does not replace the registered round-20 comparison.

## Definition
For each of the 1,681 hops: take the highest-energy image t of the relaxed DFT trajectory
(same rule as round 20). Framework = all atoms except the migrating Li in image t (relaxed).
References: per element, the mean of all neighbor distances within the first-neighbor cutoff of
the round-20 table (S5_Li.csv), measured from the Li in the relaxed first and last images
(relaxed framework of those images). Δd_relax = max over elements of (reference − nearest
distance at the TS). Elements without a cutoff are skipped, as in round 20.

## Statistic
Spearman ρ(Δd_relax, DFT barrier) on the hops of the round-20 analysis table, with 5,000
material-bootstrap draws (seed 61158), and the paired difference ρ(ESB) − ρ(Δd_relax).
Also reported: ρ(Δd_relax, Δd_unrelaxed). No pass/fail criterion (descriptive).

## Results (appended 2026-12-16 after the run; code/results/relaxdd58/results.json)
All 1,681 hops, 867 materials, no errors.
- ρ(Δd_relax, DFT barrier) = 0.39 [0.33, 0.44]
- ρ(Δd unrelaxed framework, round 20) = 0.50 [0.45, 0.55]; ρ(ESB) = 0.62 [0.57, 0.66]
- ESB − Δd_relax = +0.23 [0.17, 0.29]; Δd_relax − Δd_unrelaxed = −0.11 [−0.14, −0.08]
- ρ(Δd_relax, Δd_unrelaxed) = 0.88
Conclusion: the unrelaxed-framework Δd used in the paper is the stronger form of the baseline;
evaluating Δd in the relaxed TS structure makes it weaker, not stronger.
