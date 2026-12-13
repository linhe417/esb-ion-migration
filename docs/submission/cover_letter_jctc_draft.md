13 December 2026

Journal of Chemical Theory and Computation

Dear Editor,

Please consider the enclosed manuscript, "An Electrostatic–Steric Barrier for Ranking Ion-Migration Paths in Inorganic
Solids without Nudged Elastic Band Calculations", for publication as an Article in the Journal of Chemical Theory and
Computation.

**The problem.** Locating a migration barrier accurately requires a nudged elastic band (NEB) calculation, and in
high-throughput searches for solid electrolytes the number of hops makes one DFT-NEB calculation per hop impractical. Much
recent work in JCTC and elsewhere reduces the cost of each NEB calculation, through better initial paths or surrogate
potential energy surfaces. A complementary question is which NEB calculations to run at all. NEB-free proxies answer it, but
the simplest of them, the distance-contraction descriptor Δd (Saravanan et al., Adv. Mater. 2026), describes the bottleneck by
the single most compressed contact and discards every other contact compressed at the same time.

**The method.** We introduce the electrostatic–steric barrier (ESB), a surrogate energy of the mobile ion in the frozen host:
a screened Coulomb repulsion from framework cations plus the squared contractions of all neighbor distances, referenced to the
distances at the relaxed end sites. The bottleneck of each hop is located by a plane-wise minimax search, which on whole planes
bounds the saddle energy of the best path from below. The methodological points we think are of interest to JCTC readers are:

- **A derivation, not a fit.** The steric term is the second-order expansion of short-range repulsion about the relaxed end
  sites. This fixes its functional form and explains why references taken from the structure itself are better than
  ionic-radius sums.
- **A parameter-free prediction from the theory.** At a fixed largest contraction, barriers should rise with the number of
  contacts compressed together. A registered test confirmed this on all three test sets.
- **A controlled benchmark.** ESB has two parameters, frozen in a hashed specification before any independent test, and every
  confirmatory analysis was specified in a dated protocol before it was run. A bond-valence barrier is evaluated on exactly the
  same path grid, so that the two descriptors differ only in their energy function.
- **Low cost.** ESB needs only the crystal structure and formal charges, and takes about 4 s for 560 hops on one CPU core.

**The main results.**

- On 1,180 held-out paths, the ESB bottleneck point lies laterally closer to the NEB transition state than the straight
  line (median 0.29 versus 0.42 Å), and the ESB path follows the NEB images more closely; its position along the hop is
  poorly resolved.
- On 1,681 independent DFT-NEB Li hops, ESB outperforms Δd evaluated at the DFT transition state (Spearman ρ 0.62 versus 0.50).
- On 424 literature DFT-NEB barriers for Li, Na, K and Mg, ESB outperforms the NEB-free form of Δd (0.41 versus 0.18).
- Against an NEB-free bond-valence barrier evaluated on the same path grid, ESB is better on two of three test sets
  (including the 1,681 DFT-NEB LiTraj hops, ρ 0.62 versus 0.49) and tied on the third.
- Used as a prior for active learning, ESB reduces the number of NEB calculations needed to find 90% of fast paths by 40–59%.
  It is therefore complementary to methods that accelerate each NEB calculation.

**Limits stated in the manuscript.** Every registered test that ESB failed is reported in Table 2. Used as the initial band of a CI-NEB calculation, the ESB path did not reduce the number of
optimizer steps relative to IDPP interpolation (60 paths, CHGNet). A bond-valence barrier
computed with an NEB on its landscape remains stronger on one data set, because of the NEB rather than the bond-valence energy. ESB is weak for sulfides and for Mg structure-level
barriers. Its apparent correlation with experimental conductivity across structural families is largely an artifact of Li
disorder in ordered approximant structures, although within doping series it does rank conductivities. We therefore present
ESB as a prior for assigning migration-barrier calculations, not as a predictor of conductivity.

All input data are public, with sources and checksums listed. The reference implementation of ESB v1.0 (with a command-line
tool), the hashed specification, all dated protocols and the scripts that reproduce every number, table and figure are
available at https://github.com/linhe417/esb-ion-migration under the MIT license.

This manuscript has not been published and is not under consideration elsewhere. A preprint has been posted on arXiv ([arXiv identifier]). The authors declare no competing financial interest. The use of AI tools is disclosed in the manuscript.

Suggested reviewers are entered in the submission system.

Yours sincerely,

Jodie Yuwono (corresponding author), on behalf of both authors\
UNSW Sydney, Australia\
j.yuwono@unsw.edu.au

Linhe Zheng (first author)\
UNSW Sydney, Australia\
z5619405@ad.unsw.edu.au
