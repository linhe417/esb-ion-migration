# ESB (electrostatic–steric barrier, ΔE_ES) specification v1.0 — English translation

This is a translation of the frozen original, `ESB_spec_v1.0_zh.md` (SHA-256
`490af906275f0012d79d6dcc2649bc33f92cb4a405bd97f9d2ae0ee933815122`), which is authoritative. File names refer to the
analysis code (`analysis/src/`); in this package `src/c2_fast.py` is `esb/core.py` and `src/fast_oxi_guess.py` is
`esb/fast_oxi_guess.py` (byte-identical).

Frozen on 2026-11-12. No parameter is changed after freezing; all independent tests (LiTraj, the literature DFT
data set, etc.) follow this specification.

## ESB of a single hop

- **Framework**: the full structure with the migrating ion i and the destination site j removed (vacancy mechanism);
  for NEB data, the initial image with the migrating atom removed.
- **Charges**: formal oxidation states from the full composition, by the exact fast oxidation-state guess
  (`src/fast_oxi_guess.py`). Cations = all elements that are not anions (anions = O, S, Se, Te, F, Cl, Br, I, N),
  **including the other mobile ions**. q_m is the mobile-ion charge (1 for Li, Na and K; 2 for Mg).
- **Energy function**:

  E(x) = q_m · Σ_{cations j} q_j · erfc(r_j/ρ)/r_j + λ · Σ_{all atoms j} max(0, d_eq,j − r_j)²

  - **ρ = 1.5 Å, λ = 0.1** (ρ is called ℓ in the paper, to avoid confusion with Spearman's ρ);
  - d_eq,j: mean distance from both end sites to the neighbours of the same element as j that lie within that
    element's 1st_neigh_cutoff for this mobile ion in supplementary table S5 of Saravanan & Mo;
  - elements without d_eq do not enter the steric term; only atoms within (L/2 + 1.5 + 6.5) Å of the hop midpoint
    are included.
- **Path search**: the straight hop x₀→x₁ is cut by 7 equally spaced cross-sections (end points excluded); on each
  cross-section 81 points in the perpendicular plane (the centre, plus radii 0.15–1.5 Å in steps of 0.15 Å at
  azimuths every 45°).
- **ESB** = max over cross-sections of (min over the plane of E) − [E(x₀) + E(x₁)]/2, in relative units, used only
  for ranking.
- **ESB transition-state position**: the lowest-energy point on the highest cross-section.
- **Reference implementation**: `src/c2_fast.py`. Its Spearman ρ with the original round-15 grid implementation
  (11 cross-sections × 181 points) over 3,179 paths is 0.998.

## Combined version

- **Δd@ESB-TS**: max_j (d_eq,j − distance to the nearest atom of element j) at the ESB transition-state position,
  with d_eq as above.
- **Combination** = within each ion, the average of the rank percentiles of ESB and Δd@ESB-TS (rank averaging), with
  no fitted parameter.

## Structure level

- Hop pairs: mobile-ion pairs ≤ 7 Å apart (periodic images included). Symmetry-equivalent pairs are computed once.
- **ESB_3D**: the smallest v such that the hops with ESB ≤ v form a three-dimensional periodic network; computed by
  a union-find with periodic offsets, using the rank of the cycle space (rank 3 = 3D connected).
- Structures that do not connect are marked "non-percolating"; in statistics they take the column maximum and are
  reported separately.

## SHA-256 of code and inputs at freezing

- src/c2_fast.py `1c8e8da7fa9279db70ef40e1905ffe88878ae82fcd569ee2b848e896291959f0`
- src/combo18.py `0b043c66e0c6cc822eec2e5b7d1906deda13dac275ec7900c01d4d31ae032dd7`
- src/surrogate_round15.py `9d224c02d7b967bc6bb4daf298b3c05bccdf9f4e07ba9c3e440d67180f16c178`
- src/fast_oxi_guess.py `a535edd9ae038e65246b2236020337563ddc907430893075578c23bd97477887`
- experiments/coulomb14/oxidation.json `bbee5be85878de9da9ce721acb06e4cd8069890c9bff3d569caaa8067a2a6d23`

## Notes added with the code release (not part of the frozen text)

- The perpendicular unit vectors are e₁ = u × a/|u × a| with a the Cartesian x axis (y axis if |u_x| ≥ 0.9) and
  e₂ = u × e₁ (`_offsets` in `esb/core.py`), so values depend weakly on the orientation of the input cell.
- The UMA-NEB values in the paper were computed with periodic images of the 26 neighbouring cells only; this package
  always generates complete images. The difference is at most 0.008 (Spearman ρ > 0.99999; paper, Section 3.2).
