[Date]

[Name of the editor]
[Journal, e.g. Chemistry of Materials or Journal of Materials Chemistry A]

Dear [Dr/Prof. name],

Please consider the enclosed manuscript, "Beyond maximum contraction: an NEB-free electrostatic–steric barrier for
screening solid-state ion migration", for publication as an Article in [journal].

High-throughput searches for solid electrolytes need to rank ion-migration barriers without running a
nudged-elastic-band (NEB) calculation for every hop. A recent descriptor, the distance contraction Δd (Saravanan
et al., Adv. Mater. 2026), does this with the single largest contraction of a neighbour distance at the transition
state. Its benchmark accuracy, however, relies on transition states taken from NEB calculations.

The manuscript introduces the electrostatic–steric barrier (ESB). ESB needs only the crystal structure and formal
charges, and its full computation is given as an algorithm. ESB adds a screened Coulomb repulsion from all cations
to a squared contraction summed over all neighbours. Its two parameters were frozen before any independent test. In
two pre-registered tests on independent DFT-NEB barriers, ESB outperformed Δd:

- on 1,681 Li hops, against Δd evaluated at the DFT transition state (Spearman ρ 0.62 versus 0.50);
- on 424 literature barriers for Li, Na, K and Mg (0.41 versus 0.18).

We derive the steric part as the leading-order expansion of the short-range repulsion. A pre-registered test
supports its prediction: at a fixed largest contraction, barriers rise with the number of contacts compressed at the
same time. The effect holds on all three test sets, and on two of them after the electrostatic part is also
controlled. We also show that ESB used as a prior for active learning reduces the number of NEB calculations
needed to find fast migration paths.

We have tried to make the limits of the method as clear as its strengths:

- Every pre-registered test that ESB failed is reported in full.
- A bond-valence NEB barrier remains stronger for Li on one data set.
- We show that the apparent correlation of ESB with experimental conductivity across structural families is largely
  an artefact of Li disorder in ordered approximant structures. Within doping series, however, ESB does rank
  experimental conductivities.

All input data are public, with sources and checksums listed in the manuscript. The code, specification,
pre-registration protocols and result tables are deposited at [repository and DOI].

We believe the work will interest [journal]'s readers in computational screening of energy materials. This
manuscript has not been published and is not under consideration elsewhere. [A preprint has been posted at …, if
applicable.] The author declares no competing interests. The use of AI tools is disclosed in the manuscript.

[Optional: suggested reviewers, or reviewers to exclude, with reasons.]

Yours sincerely,

Linhe Zheng
UNSW Sydney, Australia
[email address] · [ORCID]
