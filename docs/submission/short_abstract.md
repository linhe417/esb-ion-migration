# Short abstract (for journals with a 200-word limit)

Structural descriptors that rank ion-migration barriers without a nudged-elastic-band (NEB) calculation are central
to screening solid electrolytes. The distance-contraction descriptor Δd keeps only the largest contraction of a
neighbour distance at the transition state. We introduce the electrostatic–steric barrier (ESB), an NEB-free score
that adds a screened Coulomb repulsion from all cations to a squared contraction summed over all neighbours, and
needs only the crystal structure and formal charges. With its two parameters frozen on development data, ESB beat Δd
in two pre-registered independent tests: on 1,681 DFT-NEB Li hops, against Δd evaluated at the DFT transition state
(Spearman ρ 0.62 versus 0.50), and on 424 literature DFT-NEB barriers for Li, Na, K and Mg (0.41 versus 0.18). The
steric part is the leading-order expansion of the short-range repulsion about the end-site distances; as this
predicts, barriers rise with the number of simultaneously compressed contacts at a fixed largest contraction. Used as
an active-learning prior, ESB reduced the NEB calculations needed to find 90% of fast paths by 40–59%. Against
experiment, ESB ranks compositions within doping series, but its cross-family correlation with conductivity is
confounded by Li disorder. The code, specification and protocols are released with the paper.
