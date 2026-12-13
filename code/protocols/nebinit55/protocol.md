# Round 55 — Does an ESB-guided initial path speed up CI-NEB?

Written 2026-12-12, before any NEB calculation of this round was run. Results are appended below the line at the end.
Motivation: for J. Chem. Theory Comput., test whether the ESB path is useful as an initial guess for a force-based NEB,
the standard use of a cheap path model (cf. IDPP, Smidstrup et al. 2014).

## Potential
The UMA model used for the reference barriers cannot be obtained in this computing environment. All NEB calculations of this
round therefore use the pretrained universal potential CHGNet (pip package `chgnet`, default pretrained model; the exact
package and model versions are recorded in the results). Barriers are CHGNet barriers; the comparison is between initial
paths under the same potential, not with UMA or DFT.

## Sample (fixed before any calculation)
From the UMA held-out split (results/escc_round18/analysis_table.csv, split == 'final'), paths whose UMA highest-energy image is
interior (ts_image 1..5) and whose image contains at most 160 atoms. From these, 15 paths per ion (Li, Na, K, Mg) are drawn with
numpy.random.default_rng(55055).choice without replacement, ions processed in the order Li, Na, K, Mg and candidates sorted by
(icsd, path) before drawing: 60 paths. The list is written to results/nebinit55/sample.csv before the first NEB is started.

## Procedure per path
1. End points: images 0 and 6 of the UMA path, relaxed with CHGNet at fixed cell (ASE FIRE, fmax 0.02 eV/Å, at most 500 steps).
   A path is excluded, and counted, if either relaxation does not converge or moves the migrating atom by more than 0.5 Å.
2. Arms, each with 5 intermediate images (7 in total, as in the reference data):
   - IDPP: ASE `NEB.interpolate(method='idpp')` between the relaxed end points.
   - ESB: the IDPP band, with the migrating atom of image i (i = 1..5) moved to the point of the ESB polyline at axial fraction
     s = i/6. The ESB polyline is x0, the seven plane minimisers of Algorithm 1 (v1.0, frozen parameters, computed on the relaxed
     initial end point with the migrating atom removed) at axial fractions 1/8..7/8, and x1; between vertices it is linear in s.
   - LINEAR (descriptive only): plain linear interpolation, as used for the reference data.
3. CI-NEB in ASE: `NEB(images, k=0.1, climb=True, method='improvedtangent')`, FIRE optimiser (ASE defaults), convergence
   fmax 0.05 eV/Å, at most 400 steps. Recorded: steps to convergence (400 and 'not converged' if not reached), force calls
   (5 per step), initial and final highest image energy relative to the mean of the end points, final position of the
   migrating atom in the climbing image.

## Pre-registered test
N1: paired difference in steps, D = steps(IDPP) - steps(ESB), unconverged runs counted as 400. Statistic: median D over paths
with a 95% percentile interval from 2,000 path-bootstrap draws (seed 55055); one-sided paired Wilcoxon p-value.
"ESB initialisation converges faster than IDPP" if the interval lies above 0; "slower" if below 0; otherwise "no difference".
Claims in the paper follow this verdict only.

## Descriptive (no decision)
Fraction converged per arm; per ion; median ratio of steps; absolute difference of the final barriers between arms and the
fraction within 0.02 eV (same saddle); for paths where arms differ, which barrier is lower; initial highest-image energy minus
final barrier per arm (how close the initial band is to the saddle); the same comparison for LINEAR versus ESB; wall time.

## Known limitations, stated in advance
CHGNet is not the potential of the reference barriers, and 60 paths is a small sample. The ESB band changes only the position
of the migrating atom; framework atoms follow IDPP. Convergence counts depend on optimiser and spring settings, which are
fixed above and identical for all arms.

No setting will be changed after the first NEB result is seen.

### Amendment (2026-12-12, before the first NEB calculation)
A timing test (no NEB, one force call on a 95-atom UMA image) gave 0.64 s per CHGNet force call on one CPU core; four cores
are available. To keep the run within about half a day, the descriptive LINEAR arm is dropped. The registered arms (IDPP, ESB),
the sample and all settings are unchanged. Candidate paths are sorted by (integer ICSD number, path) before drawing.

---
## Results

### Results (2026-12-12, after all 60 paths; `code/results/nebinit55/results.json`)
- Sample 60, excluded 0, analysed 60. CHGNet 0.4.2. 16.1 core-hours. The run hit a wall-clock limit twice and was resumed
  from `runs.jsonl` (interrupted paths restarted from scratch); the final 5 paths were run in two batches via an optional
  `limit` argument that only truncates the to-do list. No setting changed.
- **N1:** median D = 0 steps, 95% CI [-1, 1], one-sided Wilcoxon p = 0.46. **Verdict: no difference.**
  Median steps IDPP 57.5, ESB 58; mean 94.4 vs 85.3. ESB fewer / more / equal: 24 / 28 / 8.
- Descriptive: converged IDPP 56/60, ESB 58/60. Same saddle (within 0.02 eV) in 51/55 paths where both converged; in the other
  4 the ESB band found the lower saddle (by 0.76, 0.06, 0.03, 0.02 eV). Initial highest image minus final barrier: median
  1.36 eV (IDPP), 1.19 eV (ESB). Per ion median steps IDPP/ESB: Li 54/53, Na 59/60, K 48/42, Mg 120/91.
- Paper claim, following the verdict: ESB as an initial band does not accelerate CI-NEB.
