# Round 57: which hop to compute first inside one material

Written 2026-12-13, before any within-material statistic was computed.

## Question
The practical use of ESB: a researcher has one material and several candidate hops, and wants the fastest (lowest-barrier)
hop with as few NEB calculations as possible. Does running NEB in ESB order find it sooner than hop-length order,
the Delta-d baseline of each set, or random order?

## Data
`code/results/jctc_figs/barriers.csv` (frozen). Units are materials = (structure, mobile ion) with at least 3 hops.
- UMA held-out: structure id = first field of `id` split on '|'; group by (structure, ion).
- LiTraj nebDFT2k: structure id = first field of `id` split on '_'; group by (structure, ion).
The literature set has one hop per structure and is not used.

## Scores (lower = predicted faster)
ESB; hop length (`hop_A`); `dd` (the set's Delta-d baseline: straight-path Delta-d on UMA, Delta-d at the DFT transition
state on LiTraj); random.

## Metric
Target hops: every hop whose barrier is within 0.02 eV of the lowest barrier of its material.
K = expected number of NEB calculations, in score order, until the first target hop is computed (ties in the score broken
at random, so a tie counts as its expected position). Normalized cost c = (K - 1)/(n - 1), n = hops in the material
(0 = first guess right, 1 = last). Random order: expected c computed exactly from the number of targets.
Secondary: top-1 hit rate (P(K = 1) under random tie-breaking); within-material Spearman rho (mean).

## Registered comparison
For each set, mean paired difference in c (comparator minus ESB) over materials, 95% interval from 2,000 material-bootstrap
draws (seed 57). Verdict per comparator: "ESB better" if the interval is above 0, "ESB worse" if below, else "tie".
The main claim "ESB finds the fastest hop sooner than random order" requires "ESB better" versus random in both sets.

## Results (2026-12-13)
`code/results/withinmat57/{units.csv,results.json}`. Mean normalized cost c (0 = first NEB finds the fastest hop):
| set | materials (hops) | ESB | hop length | Delta-d | random |
|---|---|---|---|---|---|
| UMA held-out | 77 (1,162; median 11) | 0.130 | 0.129 | 0.160 | 0.398 |
| LiTraj | 173 (833; median 4) | 0.256 | 0.220 | 0.297 | 0.428 |
Paired differences (comparator minus ESB), 95% intervals: vs random +0.27 [0.22, 0.32] and +0.17 [0.13, 0.22] (ESB better,
both sets; main claim met); vs hop length -0.001 [-0.054, 0.054] and -0.036 [-0.093, 0.021] (tie); vs Delta-d +0.030
[-0.041, 0.099] and +0.041 [-0.013, 0.096] (tie). Top-1 hit rate: ESB 0.53 / 0.49, hop length 0.62 / 0.54, random 0.19 / 0.30.
Reading: inside one material, ESB finds the fastest hop far sooner than random order, but no sooner than ordering by hop
length. ESB's advantage over hop length and Delta-d appears when hops from many materials are ranked together.
