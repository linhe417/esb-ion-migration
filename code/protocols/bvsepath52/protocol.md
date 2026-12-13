# Round 52 — ESB versus an NEB-free bond-valence path barrier (BVSE-path)

Written 2026-11-20, before any BVSE-path value was computed. Results are appended below the line at the end.

## Question
The paper reports that the BVSE-NEB barrier of LiTraj (an NEB on the bond-valence landscape) is stronger than ESB on LiTraj
(rho 0.66 vs 0.62). A reviewer will ask how ESB compares with a bond-valence barrier obtained *without* an NEB. This round
computes such a barrier with exactly the path search of ESB (Algorithm 1, steps 5-7) and compares the two on the three test sets.

## Descriptor (frozen here)
BVSE-path, Delta E_BV, for one hop:
1. Framework: the end-point structure used for ESB (UMA: initial NEB image; LiTraj: first frame of the initial path; literature
   set: relaxed initial structure) with **all atoms of the mobile species removed** (BVlain convention; the migrating ion and
   the other mobile ions). Nothing relaxed. Complete periodic images within 0.5 L + 1.5 + 10 + 1 Å of the hop midpoint.
2. Charges: the formal oxidation states already used for ESB in each data set (Algorithm 1, step 1; files
   experiments/coulomb14/oxidation.json, experiments/litraj20/oxidation.json, experiments/em22/oxidation.json).
3. Energy of a probe ion m at x, as in BVlain 0.25.1 `bvse_distribution` with its defaults (r_cut = 10 Å, k = 100 nearest
   framework atoms, f = 0.74, ASE covalent radii):
   E_BV(x) = sum_{anions X} D0/2 [(exp(alpha (r_min - r)) - 1)^2 - 1]
           + sum_{cations j} 14.4 q_m q_j / sqrt(n_m n_j) * erfc(r / (f (rc_m + rc_j))) / r,
   with the softBV Morse parameters (r_min, alpha, D0) of the pair (m^{q_m}, X^{q_X}) from BVlain's cation.pkl, principal
   quantum numbers from quantum_n.pkl, and the sum restricted to the 100 nearest framework atoms within 10 Å of x.
4. Path and barrier: the 569 points of Algorithm 1, step 5 (two end sites; 7 planes x 81 points), bottleneck = plane with the
   highest plane minimum, Delta E_BV = E_BV(x_TS) - [E_BV(x_IS) + E_BV(x_FS)]/2 (eV).
5. Missing parameters: if any anion within 10 Å of the hop lacks a softBV pair parameter for (m, X^{q_X}), the hop gets no
   value and is excluded from the paired comparison; the number excluded is reported.

Implementation check (no labels): on three structures, point energies of this code must reproduce BVlain's own
`bvse_distribution` grid values at the same points to within 1e-6 eV (after BVlain's convention of removing the mobile species).

Secondary, descriptive variants (not used for any decision): (S1) the straight-path value (centre point of each plane only);
(S2) the same with the other mobile ions kept as Coulomb repulsors (charge q_m, same screening) — the framework of ESB.

## Data and comparisons (pre-registered)
ESB = the frozen v1.0 values already reported in the paper (Table 12, optimised path).
- T1 LiTraj nebDFT2k: 1,681 Li hops, target em (DFT). Spearman rho; 5,000 material-bootstrap draws, seed 52052.
  Requires nebDFT2k.zip (SHA-256 b7a99d89...207d7f), which is currently missing and must be re-downloaded with the user's OK.
- T2 literature set: 424 barriers (Li, Na, K, Mg); pooled within-ion rho; 5,000 composition-bootstrap draws, seed 52052.
- T3 UMA held-out split: 1,180 paths; pooled within-ion rho; 2,000 structure-bootstrap draws, seed 52052.
Statistic on each set: Delta rho = rho(ESB) - rho(BVSE-path) on the hops where both are defined, with the 95% percentile interval.

Decision rules, per set: "ESB better" if the interval lies above 0; "BVSE-path better" if it lies below 0; otherwise "tie".
Claims allowed in the paper:
- "ESB matches or exceeds an NEB-free bond-valence barrier" only if no set is "BVSE-path better".
- "ESB outperforms an NEB-free bond-valence barrier" only if at least two sets are "ESB better" and none is "BVSE-path better".
- Otherwise the paper states on which sets BVSE-path is better.
If T1 cannot be run, the claims are restricted to T2 and T3 and the paper says that T1 is pending.

Descriptive (no decision): per-ion rho and macro AUC-PR of BVSE-path; on LiTraj, BVSE-NEB versus BVSE-path (what the NEB on
the bond-valence landscape adds); partial rho(ESB, y | BVSE-path) and rho(BVSE-path, y | ESB); wall time per hop.

No parameter of ESB or of BVSE-path will be changed after the results are seen.

---
## Results

### Results (appended 2026-11-20, after the run; src/bvsepath52.py, results.json)
Implementation check: max |E(this code) - E(BVlain)| = 4.5e-13 eV over 900 points in three UMA structures (Li, Na, Mg). PASS.
Coverage: UMA held-out 1,180/1,180 hops; literature 412/424 (10 without a softBV pair parameter, 2 containing Pm, for which
BVlain has no principal quantum number); LiTraj not run (nebDFT2k.zip missing; re-download awaits the user's OK).

| Set | n | rho ESB | rho BVSE-path | Delta rho [95% CI] | verdict |
|---|---|---|---|---|---|
| UMA held-out (pooled within ion) | 1,180 | 0.754 | 0.497 | +0.257 [+0.185, +0.321] (2,000 structure draws) | ESB better |
| Literature (pooled within ion) | 412 | 0.426 | 0.404 | +0.023 [-0.086, +0.143] (5,000 composition draws) | tie |
| LiTraj | — | — | — | pending | — |

Claims (rules above): "matches or exceeds" holds on the two sets run; "outperforms" is not established (one of two sets);
the LiTraj test is pending, so the paper states that T1 is pending.

Descriptive (no decision): macro AUC-PR ESB / BVSE-path 81.5 / 69.7 (UMA), 71.5 / 68.7 (literature). Per ion, BVSE-path is
higher than ESB for Li (0.53 vs 0.40) and Na (0.57 vs 0.31) on the literature set and lower for K and Mg. Partial rho
(ESB | BVSE-path) 0.67 and (BVSE-path | ESB) 0.15 on UMA; 0.26 and 0.29 on the literature set (the two are complementary there).
S1 straight path: 0.49 (UMA), 0.19 (literature). S2 with the other mobile ions kept as Coulomb repulsors: 0.70 (UMA, below
ESB 0.75) and 0.54 (literature, above ESB 0.43) -- registered as descriptive, so it is reported but not claimed. Median time
per hop for BVSE-path: see results.json (sec_per_hop_median).

### T1 LiTraj (appended 2026-12-13, after the run)
nebDFT2k.zip re-downloaded with the user's OK from the official LiTraj link; SHA-256 b7a99d89...207d7f matches the value above.
No setting changed. `src/bvsepath52.py features` (cached csv for T2/T3 reused), then `analyse_litraj`, which runs T1 alone and
merges it into results.json (T2/T3 entries unchanged; their grid cache is not shipped).
Coverage 1,674/1,681 (7 without a softBV pair parameter).

| Set | n | rho ESB | rho BVSE-path | Delta rho [95% CI] | verdict |
|---|---|---|---|---|---|
| LiTraj | 1,674 | 0.618 | 0.489 | +0.129 [+0.080, +0.181] (5,000 material draws) | ESB better |

Claims (rules above): ESB better on UMA and LiTraj, tie on the literature set, BVSE-path better on none, so both
"matches or exceeds" and "outperforms an NEB-free bond-valence barrier" hold.
Descriptive: partial rho (ESB | BVSE-path) 0.46, (BVSE-path | ESB) 0.18. BVSE-NEB (0.667) minus BVSE-path: +0.177
[+0.137, +0.219], i.e. the NEB on the bond-valence landscape, not the bond-valence energy itself, is what makes BVSE-NEB
stronger than ESB on LiTraj. S1 straight 0.35; S2 mobile ions kept 0.60. Macro AUC-PR ESB / BVSE-path 76.5 / 70.6.
