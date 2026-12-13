# Round 54 — Does the ESB path search locate the NEB transition state?

Written 2026-12-12, before any transition-state position from this round was computed. Results are appended below the line
at the end. Motivation: for J. Chem. Theory Comput., the claim that ESB "locates the bottleneck of each hop without an NEB"
should be tested geometrically, not only through barrier rankings.

## Data
UMA-NEB (figshare 10.6084/m9.figshare.32221506; umaneb_data.zip md5 e8645198263ca822ba280dc1fd215ec1, UMA_NEB_energy.csv
md5 7872731c57370a28cf158dac50fc9966, re-downloaded 2026-12-12, checksums identical to the 2026-11-12 download).
Primary set: the held-out split (1,180 paths; split column of results/escc_round18/analysis_table.csv, value 'final').
The development split (1,999 paths) is reported descriptively only.

## Quantities (frozen here)
For each path, with the 7 CI-NEB images, the migrating atom k (furthest-moving atom of the mobile species), x0 and x1 its
positions in images 0 and 6 (minimum image), u = (x1 - x0)/L:
- x_NEB: position of atom k in the highest-energy image (ts_image of results/uma_neb/path_barriers.csv), minimum image
  relative to x0. Paths whose highest-energy image is an end image (0 or 6) are excluded from the geometric comparison;
  their number is reported.
- x_ESB: the minimiser x_TS of Algorithm 1, step 6 (v1.0 grid, frozen parameters), computed on the framework of image 0
  exactly as for the reported ESB values. The implementation must reproduce the ESB value of esb.neb.esb_neb for every path to
  within 1e-9 (check, no labels).
- Straight-line reference: x_mid = (x0 + x1)/2 (the usual transition-state guess of linear or IDPP interpolation for a
  symmetric hop) and, for the lateral comparison, the straight line itself.
- Lateral error: with P the projector onto the plane perpendicular to u and origin x0,
  e_lat(ESB) = |P(x_ESB - x_NEB)|, e_lat(line) = |P(x_NEB - x0)| (= the offset h of the NEB transition state from the line).
- Total error: e(ESB) = |x_ESB - x_NEB|, e(mid) = |x_mid - x_NEB|.
- Path deviation: for the five interior images i = 1..5, the distance of atom k to the ESB polyline
  (x0, the seven plane minimisers in order, x1) and to the straight segment x0-x1; per path, the mean over i.

## Pre-registered tests (UMA held-out split)
Statistic: the median over paths of the paired difference D = e(reference) - e(ESB) (positive = ESB closer), with a 95%
percentile interval from 2,000 structure-bootstrap draws (seed 54054); also the one-sided paired Wilcoxon p-value.
- G1 lateral error, all eligible paths: pass if the interval of median D_lat lies above 0.
- G2 lateral error, paths with h >= 0.30 Å (NEB transition state clearly off the straight line): pass if the interval of
  median D_lat lies above 0.
- G3 path deviation (mean over interior images), all paths: pass if the interval of median D_path lies above 0.
Claims allowed in the paper: "ESB locates the lateral position of the NEB bottleneck better than the straight line" only if G1
and G2 pass; "the ESB path follows the NEB path more closely than the straight line" only if G3 passes. If G1 fails, the
paper says that the ESB transition-state point is not closer to the NEB transition state than the straight line.

## Descriptive (no decision)
Total error e(ESB) versus e(mid); per ion; fractions within 0.25 and 0.50 Å; the along-hop fraction of the ESB bottleneck plane
versus the fractional position of the NEB transition state (image spacing L/6 limits this comparison); the same quantities on
the development split; Spearman correlation between e_lat(ESB) and the absolute rank error of ESB.

## Known limitations, stated in advance
The reference transition state is a UMA CI-NEB image, not DFT. With 7 images, the along-hop position of x_NEB is resolved
only to about L/6; the lateral comparison is therefore primary. The ESB grid has radial steps of 0.15 Å and angular steps of
45 degrees, so e_lat(ESB) cannot be resolved below roughly 0.1 Å. The NEB framework relaxes; ESB uses the frozen image 0.

No parameter of ESB will be changed after the results are seen.

---
## Results

### Results (appended 2026-12-12, after the run; analysis/src/tsgeom54.py, results/tsgeom54/results.json, paths.csv)
Data check: re-downloaded figshare files have the md5 sums recorded on 2026-11-12. Implementation check: the ESB value of every
path (3,179) reproduces esb.neb.esb_neb exactly (max |diff| = 0). PASS. No UMA path has its highest-energy image at an end
point, so no path was excluded. Two K paths that path_barriers.csv labels by their moving atom (O) were matched by (icsd, path).

Disclosure: round 17b (2026-11-12, descriptive, earlier 11 x 181 grid, all 3,179 paths) had already reported median total
errors of 0.42-0.58 Å for the ESB point and 0.48-0.65 Å for the midpoint. The lateral and path-deviation tests below are new.

UMA held-out split (1,180 paths; median offset of the NEB TS from the straight line h = 0.42 Å; 66.5% with h >= 0.30 Å):
- G1 lateral error, all paths: median e_lat 0.29 Å (ESB) vs 0.42 Å (line); median paired difference +0.047 Å [0.004, 0.090];
  Wilcoxon p = 9e-20. PASS.
- G2 lateral error, h >= 0.30 Å (785 paths): 0.38 vs 0.56 Å; median paired difference +0.16 Å [0.13, 0.22]; p = 1e-38. PASS.
- G3 path deviation (mean over the five interior images): 0.22 vs 0.32 Å; +0.054 Å [0.033, 0.080]; p = 8e-41. PASS.
=> Claims allowed: "ESB locates the lateral position of the NEB bottleneck better than the straight line" and "the ESB path
   follows the NEB path more closely than the straight line".
Descriptive: total error 0.50 Å (ESB point) vs 0.58 Å (midpoint), median paired difference +0.009 [0.000, 0.054]; the along-hop
position is poorly resolved (Spearman rho between the ESB bottleneck plane fraction and the NEB TS fraction 0.32). Lateral error
within 0.25 Å: 43% (ESB) vs 29% (line); within 0.50 Å: 74% vs 60%. ESB is laterally closer for 59% (Li), 62% (Na), 64% (K) and
65% (Mg) of paths. Development split (1,999 paths): the same pattern (G1 +0.061 [0.000, 0.104]; G2 +0.16 [0.15, 0.21];
G3 +0.065 [0.043, 0.082]).
