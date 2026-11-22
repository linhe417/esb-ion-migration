[Date]

[Name of the editor]
npj Computational Materials

Dear [Dr/Prof. name],

Please consider the enclosed manuscript, "An NEB-free electrostatic–steric barrier ranks ion migration paths in inorganic
solids", for publication as an Article in npj Computational Materials.

**Why it matters to computational materials scientists.** High-throughput searches for battery materials need to rank
ion-migration paths, and the accurate route, a nudged-elastic-band (NEB) calculation per hop, is the bottleneck. NEB-free
proxies exist, but the simplest of them, the recent distance-contraction descriptor Δd (Saravanan et al., Adv. Mater. 2026),
keeps only the single largest contraction of a neighbour distance. Because short-range repulsion is additive over contacts,
any descriptor built on one extreme distance discards information that the physics says should matter.

**What is new.**

- We introduce the electrostatic–steric barrier (ESB). It needs only the crystal structure and formal charges, and it runs in
  seconds per structure. It adds screened repulsion from framework cations to the squared contractions of all neighbours, which
  is the second-order expansion of the short-range repulsion.
- Its two parameters were frozen in a hashed specification before any independent test, and every confirmatory analysis was
  registered in a dated protocol. The manuscript lists all of them, including the ones ESB failed (Table 2).
- On 1,681 independent DFT-NEB Li hops, ESB outperforms Δd evaluated at the DFT transition state (Spearman ρ 0.62 versus 0.50).
- On 424 literature DFT-NEB barriers for Li, Na, K and Mg, ESB outperforms the NEB-free form of Δd (0.41 versus 0.18).
- Against a bond-valence barrier evaluated on the same paths without an NEB, ESB is better on one test set and tied on another.
  [Update after the LiTraj comparison.]
- A registered test confirms the predicted additivity: at a fixed largest contraction, barriers rise with the number of
  compressed contacts.
- As a prior for active learning, ESB reduces the NEB calculations needed to find 90% of fast paths by 40–59%.

**Limits stated in the manuscript.**

- A bond-valence NEB barrier remains stronger on one data set.
- The apparent agreement of ESB with experimental conductivity across structural families is largely an artefact of Li
  disorder in ordered structures. Within doping series, however, ESB does rank conductivities.

All input data are public, and their sources and checksums are listed. The code, specification, protocols and result tables are
deposited at [repository and DOI].

This manuscript has not been published and is not under consideration elsewhere. [A preprint has been posted at …, if
applicable.] The authors declare no competing interests. The use of AI tools is described in the Methods.

[Optional: suggested reviewers (name, affiliation, e-mail, reason), and reviewers to exclude, with reasons.]

Yours sincerely,

Linhe Zheng
UNSW Sydney, Australia
[email address] · [ORCID]
