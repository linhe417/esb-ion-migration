"""Text of the npj-format manuscript (HTML with [[key]] citations). Numbers are those of v4.4 (all generated from result files)
plus the round-52 BVSE-path results, which are filled in from experiments/bvsepath52/results.json by build_npj.py."""

TITLE = 'An NEB-free electrostatic–steric barrier ranks ion migration paths in inorganic solids'

AUTHORS = '''<div class="authors">Linhe Zheng<sup>1</sup> <span class="todo">[and co-authors, if any]</span></div>
<div class="affil"><sup>1</sup>UNSW Sydney, Sydney, NSW, Australia <span class="todo">[school or department]</span>.
Correspondence: <span class="todo">[e-mail address]</span></div>'''

ABSTRACT = '''Ranking ion-migration paths without a nudged-elastic-band (NEB) calculation for every hop would remove a bottleneck in
computational screening of battery materials. Here we introduce the electrostatic–steric barrier (ESB), computed from the crystal
structure and formal charges in seconds per structure. ESB adds screened repulsion from framework cations to the squared
contractions of all neighbour distances, the second-order expansion of short-range repulsion. With parameters frozen before
testing, ESB outperforms the distance-contraction descriptor Δd evaluated at the DFT transition state on 1,681 Li hops (Spearman
ρ 0.62 versus 0.50), outperforms its NEB-free form on 424 literature barriers for Li, Na, K and Mg (0.41 versus 0.18), and matches
or exceeds an NEB-free bond-valence barrier on two test sets. At a fixed largest contraction, barriers rise with the number of
compressed contacts. As an active-learning prior, ESB cuts the NEB calculations needed to find 90% of fast paths by 40–59%.'''

INTRO = '''
<p>Solid-state batteries need inorganic conductors in which Li<sup>+</sup>, Na<sup>+</sup>, K<sup>+</sup> or Mg<sup>2+</sup> ions
move quickly[[bachman,famprikis]], and computational screening ranks thousands of candidate structures by descriptors computed from
the crystal structure[[sendek,muy,zhang,mp]]. For an individual migration path the decisive quantity is the activation barrier,
which is obtained accurately with the climbing-image nudged-elastic-band (NEB) method[[henkelman,sheppard]]. A density-functional
(DFT) NEB calculation costs tens to hundreds of CPU-core hours per path, and even with machine-learned interatomic potentials it is
impractical to run one for every hop of every candidate. Design principles such as body-centred-cubic anion frameworks[[wang]],
concerted migration[[he]] and high-entropy site-energy overlap[[zeng]] explain particular families but are not evaluated per path.</p>

<p>Two kinds of NEB-free proxies are in use. Energy landscapes of the frozen host combine a short-range term with electrostatics:
bond-valence site-energy (BVSE) maps add a Morse-type bond term to a screened Coulomb repulsion between the mobile ion and the other
cations[[adams2009,brown,softbv,adams2011,avdeev]] and take the barrier from a percolation analysis[[nakayama,xiao]] or from an NEB on
the landscape, and related approaches use the DFT electrostatic potential or charge density of the host[[france,zimmermann,rong2016,kahle2018]];
composition-level descriptors follow scaling relations within material classes[[sotoudeh]]. Geometric descriptors are simpler still.
The distance contraction Δd of Saravanan et al.[[saravanan]] is the largest reduction of a neighbour distance of the mobile ion at
the transition state relative to its end sites. It transfers across Li, Na, K and Mg chemistries, but its benchmark accuracy is
obtained with transition states from NEB calculations with a machine-learned potential[[uma]], and used as a hard filter it can
discard good conductors: in the screen reported below, a structure-level threshold of Δd = 0.65 Å rejects the ordered approximant of
the argyrodite Li<sub>6</sub>PS<sub>5</sub>Cl[[deiseroth]], a known superionic conductor.</p>

<p>The reason is structural. Written as max<sub><i>j</i></sub> <i>c<sub>j</sub></i>, where <i>c<sub>j</sub></i> is the contraction
of the distance to neighbour <i>j</i>, Δd keeps only the single largest contraction and discards every other contact compressed at
the same time, and it does not distinguish an approached anion from a highly charged cation (Fig. 1a–c). Short-range repulsion,
however, is additive over contacts. A descriptor that keeps only the largest contraction therefore discards information that the
physics says should matter, and the same holds for any geometric descriptor built on a single extreme distance. What is missing is a
barrier proxy that needs only the crystal structure, keeps every compressed contact and knows which atoms are being approached.</p>

<p>Here we introduce the electrostatic–steric barrier (ESB), which adds a screened Coulomb repulsion from framework cations to the
sum of squared neighbour contractions and locates the transition state of each hop by a minimax search over cross-sections of the
frozen framework. Its two parameters were fixed on development data, its complete specification was written down and hashed before
any independent test, and every confirmatory analysis was specified in a dated protocol before it was run[[nosek]]. We
find that ESB outperforms Δd on two independent sets of DFT-NEB barriers, including Δd evaluated at the DFT transition state, and
matches or exceeds a bond-valence barrier evaluated on the same paths; that its steric part is the second-order expansion of the
short-range repulsion, with the predicted consequence that barriers rise with the number of contacts compressed together; and that,
used as a prior for active learning, it reduces the number of NEB calculations needed to find fast paths. Against experiment, ESB
ranks conductivities within doping series, but its correlation across structural families is largely an artefact of Li disorder.</p>
'''

RESULTS = '''
<h3>ESB adds cation repulsion to squared neighbour contractions</h3>
<p>ESB scores a vacancy hop of a mobile ion <i>m</i> from its site <b>x</b><sub>IS</sub> to an empty neighbouring site
<b>x</b><sub>FS</sub>. A probe ion is moved through the frozen framework of the end-point structure, and the surrogate energy</p>
<p class="eq"><i>E</i>(<b>x</b>) = <i>E</i><sub>el</sub>(<b>x</b>) + <i>λE</i><sub>st</sub>(<b>x</b>), &nbsp;
<i>E</i><sub>el</sub> = <i>q<sub>m</sub></i> Σ<sub><i>j</i>∈cations</sub> <i>q<sub>j</sub></i> erfc(<i>r<sub>j</sub></i>/<i>ℓ</i>)/<i>r<sub>j</sub></i>, &nbsp;
<i>E</i><sub>st</sub> = Σ<sub><i>j</i></sub> max(0, <i>d</i><sub>eq,<i>j</i></sub> − <i>r<sub>j</sub></i>)<sup>2</sup> &nbsp; (1)</p>
<p class="noindent">is evaluated at 569 points between the two sites (Methods). The electrostatic part counts every nearby cation
with its formal charge, screened to short range by the erfc kernel of Ewald and Wolf summation[[wolf]]. The steric part penalises
approach closer than the equilibrium distances <i>d</i><sub>eq</sub> seen at the end sites, with one reference per element, and adds
the squared contractions of all neighbours, where Δd keeps the largest linear contraction of the nearest atom of each element. The
barrier Δ<i>E</i><sub>ES</sub> is the highest of the lowest values found on seven planes cut across the hop, minus the mean of the two
end sites, the kinetically resolved form used for barriers and descriptors[[vanderven,saravanan]]. Because the framework does not
relax and anion attraction is omitted, Δ<i>E</i><sub>ES</sub> is a ranking score rather than a barrier in eV.</p>

<p>The squared form follows from the short-range repulsion. If the mobile ion interacts with neighbour <i>j</i> through a Coulomb
term and a Born–Mayer repulsion[[born]], compressing the distance by <i>c<sub>j</sub></i> = <i>d</i><sub>eq,<i>j</i></sub> −
<i>r<sub>j</sub></i> raises the energy by ½<i>k<sub>j</sub>c<sub>j</sub></i><sup>2</sup> to second order, with <i>k<sub>j</sub></i>
the curvature of the pair potential at the end-site distance (Fig. 1d). The first-order terms cancel because the end site is at
mechanical equilibrium, and because pair contributions add, the steric penalty is Σ<sub><i>j</i></sub>½<i>k<sub>j</sub>c<sub>j</sub></i><sup>2</sup>,
which with a common stiffness is <i>E</i><sub>st</sub>. The expansion is of leading order only, since the bottleneck lies far from
the end site, and it implies that ESB is meaningful only for relaxed structures. It accounts for two observations reported below:
references from ionic-radius sums are worse than end-site references, because only end-site distances are equilibrium distances of
the actual structure, and Δd cannot register several contacts compressed at the same time.</p>

<p>Figure 1e,f follows the computation for a Li vacancy hop in Li<sub>6</sub>BeZrF<sub>12</sub> (ICSD 18004; hop length 3.07 Å,
UMA-NEB barrier 0.41 eV). The straight line passes close to a fluoride ion, and the lowest crossing of the bottleneck plane lies
0.60 Å off the line; the optimised path gives Δ<i>E</i><sub>ES</sub> = 0.104, about half the straight-path value of 0.215. The
screening length <i>ℓ</i> and the steric weight <i>λ</i> were selected from 48 combinations on the development split of the UMA-NEB
barriers of ref. [[saravanan]] (295 structures, 1,999 paths) and frozen at <i>ℓ</i> = 1.5 Å and <i>λ</i> = 0.1. ESB needs no NEB,
machine-learned potential or DFT calculation: a structure with 560 hops up to 7 Å takes about 4 s on one CPU core.</p>

<h3>ESB outperforms Δd evaluated at the DFT transition state</h3>
<p>Table 1 lists the data sets, and Table 2 every registered test with its outcome. On the 87 held-out UMA structures (1,180 paths), ESB ranks the barriers better than the NEB-free
straight-path Δd in every ion (Spearman ρ 0.74–0.79 against 0.45–0.63; Fig. 2c), and the registered criterion against the authors'
NEB-free screening code was met in all four ions (Supplementary Note 1). On the development structures for which the authors'
NEB-based Δd is available, NEB-free ESB is better for K and indistinguishable for Li, Na and Mg.</p>

<p>The first independent test used 1,681 Li hops in 867 Materials Project structures with DFT climbing-image NEB barriers from
LiTraj[[litraj]], evaluated once with the frozen specification. ESB reached ρ = 0.62 [0.57, 0.66] against 0.50 [0.45, 0.55] for
Δd evaluated at the DFT transition state, a difference of +0.12 [0.07, 0.17] (Fig. 2a; bracketed values are 95% intervals). The
advantage is not caused by the 215 hops whose highest-energy image is an end point: on the 1,466 hops with an interior transition
state, ρ is 0.64 for ESB and 0.55 for Δd (difference interval [0.05, 0.13], post hoc). ESB leads Δd for oxides (n = 1,443; 0.62
versus 0.51) and halides (0.56 versus 0.28), is level for nitrides (0.70 versus 0.68), and every descriptor is weak for sulfides
(n = 83; ESB 0.18, Δd 0.14). The third registered comparison failed: the BVSE-NEB barrier published with LiTraj, which requires an
NEB on the bond-valence landscape and from which the DFT paths were initialised, is stronger than ESB (ρ = 0.66; difference −0.05
[−0.08, −0.01]). A post hoc disagreement analysis shows what a Δd filter would discard: the threshold Δd &gt; 0.65 Å rejects 1,299 of
the 1,681 hops, and of the 310 rejected hops that ESB places in its top 30%, 70% have DFT barriers below 0.5 eV, against 45% overall.</p>

<p>The second independent test asked whether ESB transfers across ions. The literature compilation of Devi et al.[[devi]] provides
relaxed end points and published DFT-NEB barriers; after the registered exclusions it contains 424 barriers for Li (173), Na (108),
Mg (107) and K (36) in 275 compositions. Without a transition state the comparison is with the authors' NEB-free screening code,
matched for 413 entries. All three registered criteria passed: ESB exceeded the screening Δd (pooled within-ion ρ 0.41 versus 0.18;
difference +0.23 [0.13, 0.33]), its correlation was positive with an interval above zero for Li, Na and Mg but not for K
(0.28 [−0.07, 0.57], n = 36), and it exceeded hop length (+0.39 [0.27, 0.50]). Correlations are lower than on LiTraj, as expected for
barriers from heterogeneous DFT settings and chemistries[[ong2011,canepa]]; on the GGA-only subset (n = 377) ESB reaches 0.46.</p>

<p>Because ESB and bond-valence landscapes both add electrostatics to a short-range term, we also compared ESB with a bond-valence
barrier obtained without an NEB. In a registered test, the BVSE energy of BVlain[[bvlain]] was evaluated on exactly the 569 points
of the ESB path search, so that the two descriptors differ only in their energy function (Methods). On the UMA held-out split ESB was
better (ρ {uma_esb} versus {uma_bv}; difference {uma_d}); on the literature set the two were tied ({lit_esb} versus {lit_bv} on the
{lit_n} entries with bond-valence parameters; difference {lit_d}), with the bond-valence path barrier stronger for Li and Na and ESB
stronger for K and Mg (Fig. 2b,c). On the literature set each carries information the other lacks (partial ρ {lit_p1} for ESB given
the bond-valence barrier and {lit_p2} for the reverse). <span class="todo">The LiTraj comparison is pending, because the trajectory
archive must be downloaded again.</span> By the registered rules, ESB matches or exceeds the NEB-free bond-valence barrier on the
two sets tested, but outperforming it is not established. A variant registered as descriptive, which also keeps the other mobile
ions as Coulomb repulsors, is stronger on the literature set ({lit_s2}) and weaker than ESB on the UMA held-out split ({uma_s2}).</p>

<h3>Simultaneously compressed contacts add up</h3>
<p>Three analyses locate the information that the steric part adds to Δd. First, a controlled ladder evaluates steric forms at
the same point, the NEB transition state, with the same unrelaxed framework and references and no electrostatics, changing one
ingredient at a time (Fig. 3a). Summing contractions linearly over elements never helps; squaring the contractions before summing
them is the only step that helps significantly on every data set (+0.05 to +0.10 in ρ); and adding all atoms helps on UMA but hardly
on LiTraj. A squared sum acts as a soft maximum: the largest contraction still dominates, but secondary contractions are added
instead of discarded.</p>

<p>Second, truncating the steric sum to the <i>k</i> nearest atoms of each element shows that most of the gain is already present
at <i>k</i> = 1 (Fig. 3b). With only the nearest atom of each element, the steric barrier reaches a mean held-out ρ of 0.71 against
0.56 for the straight-path Δd: about 78% of its gain over Δd comes from squaring and summing over elements, the second neighbour adds
about 21% and more distant neighbours about 2%; on LiTraj 77% of the gain is present at <i>k</i> = 1. The registered hypothesis that
the remaining information comes almost entirely from the second neighbour held on average but not for Mg, which needs more distant
neighbours.</p>

<p>Third, the derivation predicts that among paths with the same largest contraction <i>C</i><sub>max</sub> the barrier must rise
with the number of contacts compressed at the same time. We measured this at the ESB transition state by <i>m</i> =
Σ<sub><i>j</i></sub><i>c<sub>j</sub></i><sup>2</sup>/<i>C</i><sub>max</sub><sup>2</sup>, a quantity with no fitted parameter that had
not been computed before, and registered the within-ion partial Spearman correlation ρ(barrier, <i>m</i> | <i>C</i><sub>max</sub>) as
the test, requiring an interval above zero on at least two of the three test sets. The prediction held on all three: 0.30
[0.18, 0.42] on the UMA held-out split, 0.09 [0.03, 0.16] on LiTraj and 0.14 [0.01, 0.24] on the literature set (Fig. 3c,d). On its
own <i>m</i> is unrelated to the barrier (ρ between −0.05 and 0.07); it carries information only once the largest contraction is
fixed, which is the signature of additivity. The median bottleneck has <i>m</i> ≈ 3, as expected for an ion crossing a triangular
anion window. In a registered follow-up that also controls for the electrostatic part and the hop length, the effect remains on the
UMA held-out split (0.24 [0.13, 0.34]) and on LiTraj (0.16 [0.10, 0.22]) but not on the literature set (−0.01 [−0.12, 0.11]), where
<i>m</i> follows the electrostatic part. Two qualifications apply. The derivation was written after the ladder had shown that
squaring is the decisive step, so the prediction is new in the quantity tested rather than blind to that finding. And a refinement
that scales the stiffness of each anion contact by |<i>z</i><sub>X</sub>|/<i>r</i><sub>0</sub><sup>2</sup> failed its registered
development gate (Δρ = −0.000 [−0.012, +0.010]), so the theory fixes the functional form but not the relative stiffness of different
elements. Contacts with framework cations, which have no equilibrium bond, are an essential part of the steric term: keeping only
anion contacts lowers ρ by 0.11 on the UMA held-out split and by 0.06 on LiTraj.</p>

<h3>The electrostatic and steric parts capture complementary physics</h3>
<p>On the UMA barriers the steric part alone retains almost all of the performance (held-out ρ 0.74 versus 0.75 for the full ESB),
and the electrostatic part alone is weaker (0.61). On the two independent DFT sets the order reverses: electrostatics alone matches
or beats the full ESB (LiTraj 0.66 versus 0.62; literature set 0.43 versus 0.42), and the steric part alone is the weakest (Fig. 4a).
Both parts therefore carry information that Δd lacks, and their relative weight depends on the data. The sets differ in level of
theory (machine-learned potential versus DFT), chemistry (86% of LiTraj hops are in oxides, whereas the literature set is dominated by
electrode materials) and selection. The path search improves the full ESB on three of the four sets (+0.03 to +0.08 in ρ) and is
neutral on the UMA held-out split (−0.01).</p>

<p>A post hoc scan of the steric weight shows a broad plateau (Fig. 4b). With element-specific end-site references every <i>λ</i>
&gt; 0 gives a mean held-out ρ of 0.72–0.76, whereas references from ionic-radius sums[[shannon]] give 0.45–0.69, so the references,
not the exact weight, are essential. Weights re-tuned on one data set do not transfer to the others (Fig. 4c): weights tuned on either
DFT set lose 0.13–0.14 on UMA, and weights tuned on UMA lose on both DFT sets, so that the frozen v1.0 (mean ρ 0.60 over the three
evaluation sets) is better than any single-set optimum (0.57–0.59). A smaller steric weight, <i>λ</i> = 0.03, would be better than
v1.0 on all three sets at once (ρ 0.76, 0.64 and 0.45); because it was found on the evaluation data, it is a candidate for a revised
specification, not a result.</p>

<h3>ESB reduces the cost of NEB campaigns</h3>
<p>We simulated NEB campaigns offline, with each calculation revealing one known barrier and a strategy choosing the order, and
registered as the outcome the number of calculations needed to find 90% of the fast paths (below 0.3 eV). Because the ESB parameters
were selected on UMA development structures, the UMA pool is restricted to the held-out structures, as registered before it was
computed. Active learning with an ESB prior (a random forest[[breiman]] refitted after every batch, choosing paths by a lower
confidence bound[[lookman]] and starting from the 20 lowest-ESB paths) needed 910 calculations on LiTraj and 180 on the held-out UMA
Li paths, 40% and 59% fewer than random order and fewer than the same learner without ESB features (1,060 and 220; Fig. 5a,b). The
static ESB order alone saved 29% on LiTraj, narrowly missing the registered 30%, and 49% on the held-out UMA Li paths, where it tied
with hop length. On LiTraj the static BVSE-NEB order (1,000) is better than the static ESB order but worse than active learning with
the ESB prior. As a static filter, running NEB only on the top half of the ESB ranking of each ion recovers on average 84% of the
low-barrier held-out paths, against 73% for the straight-path Δd and 75% for hop length (Fig. 5c).</p>

<p>Applied to the 1,834 Li-containing Materials Project structures of the BVEL13k set[[litraj]] that contain no redox-active
transition metal, the structure-level ESB (the barrier at which the hops first percolate in three dimensions) is finite for 1,499
structures and ranks known conductors high (best polymorph, percentile of the ranking): Li<sub>3</sub>N[[alpen]] 0.7% (first of
1,499), Li<sub>4</sub>GeS<sub>4</sub> 6.9%, Li<sub>3</sub>PS<sub>4</sub> 8.3%, Li<sub>6</sub>PS<sub>5</sub>Cl[[deiseroth]] 9.4%,
Li<sub>7</sub>P<sub>3</sub>S<sub>11</sub> 16.5% and Li<sub>7</sub>La<sub>3</sub>Zr<sub>2</sub>O<sub>12</sub>[[murugan]] 19.9%. It
correlates with the published BVSE percolation barrier at ρ = 0.71. Once percolation is taken into account, Δd and ESB agree on almost
all top-ranked structures: only 4 of the 149 structures in the ESB top 10% would be rejected by the structure-level Δd threshold,
among them Li<sub>6</sub>PS<sub>5</sub>Cl (Supplementary Note 7). The value of ESB therefore lies in path-level ranking and in
assigning NEB calculations rather than in a distinct set of discoveries.</p>

<h3>Across families, experimental conductivity is confounded by Li disorder</h3>
<p>ESB ranks single-hop barriers, whereas room-temperature conductivity also depends on carrier concentration, disorder, prefactors
and microstructure. In eight registered doping series from the USMNet compilation[[usmnet]] (70 compositions, each with its own
refined structure), the structure-level ESB ranks the conductivities with a mean within-series ρ of 0.56 (seven of eight series
positive; one-sided permutation p = 0.002), whereas the BVSE percolation barrier does not (−0.07) and Δd carries part of the signal
(0.34; Fig. 6a). The registered criterion for ESB exceeding Δd within series was met, but with seven of the eight series containing
only three to five compositions, a sign test gives only p = 0.14. Over all 22 families with within-family pairs (970 pairs), no
descriptor orders the pairs significantly better than chance (concordance: ESB 0.61, Δd 0.63, volume per anion 0.61, BVSE 0.35).</p>

<p>Across families, the correlation of ESB with conductivity is largely an artefact (Fig. 6b). Ordered approximants of Li-disordered
structures contain unphysical Li–Li contacts below 2 Å (60 of 163 records), fast conductors are often Li-disordered, and these
contacts lower ESB. A binary clash flag alone correlates with log σ at ρ = 0.44, close to ESB itself (0.48); among records without
clashes ESB falls to 0.18 (n = 95). The same confound appears in the OBELiX database[[obelix]], where partial Li occupancy in the
refined structure alone correlates with log σ at ρ = 0.40 [0.20, 0.53]. ESB does not track the measured activation energy on
clash-free records (ρ = 0.15 [−0.15, 0.38]) or the first-principles diffusion coefficients of Kahle et al.[[kahle2020]] at 1000 K
(Supplementary Note 11). Structure-based descriptors and models of experimental conductivity[[hargreaves]] should therefore be
compared against a disorder baseline.</p>
'''

DISCUSSION = '''
<p>Δd records how strongly the mobile ion is squeezed at its tightest contact. The controlled ladder, the truncation analysis and
the multiplicity test show that the decisive change is to square contractions before adding them, and the second-order expansion
explains why: to leading order, the short-range repulsion of each contact grows with the square of its compression, and contacts add.
The squared sum is therefore the energy of the compressed contacts rather than an empirical soft maximum. The principle is not specific
to Δd. Any descriptor that keeps only the most extreme interatomic distance discards additive short-range repulsion, and a squared
sum over contacts, referenced to the end-site distances of the same structure, recovers it at no extra cost.</p>

<p>The electrostatic part measures by whom the ion is squeezed. Identical contractions next to a highly charged cation or next to an
anion carry different energy costs, and only <i>E</i><sub>el</sub> separates them; per path, it is the counterpart of the observation
that frameworks in which Li meets few non-Li cations favour fast transport[[jun]]. The present electrostatic part is a
cation-repulsion proxy with formal charges. It omits anion attraction, dielectric screening and polarisation, which may explain why
sulfides remain the weakest chemistry for every descriptor; in sulfide argyrodites, lattice polarisability is known to shift the
activation energy[[kraft]]. That the frozen balance of the two parts, which is optimal on neither independent set, still beats Δd at
the DFT transition state, and that no re-tuned balance does better on average, makes keeping both parts the robust choice.</p>

<p>ESB and bond-valence landscapes rest on the same physics, electrostatic repulsion plus a short-range term, but ESB needs no fitted
pair parameters, because its short-range term is referenced to distances in the structure itself. Evaluated on the same path grid,
the bond-valence energy is weaker than ESB on the UMA held-out barriers and tied with it on the literature barriers, where the two are
complementary; with an NEB on the bond-valence landscape it is stronger than ESB on LiTraj, whose DFT paths were initialised from that
NEB. That keeping the other mobile ions as repulsors strengthens the bond-valence path barrier suggests that the two approaches
converge when given the same ingredients. A combined landscape is a natural next step, but it would have to be frozen and tested on
new data.</p>

<p>ESB is suited to ranking single-hop barriers, assigning NEB calculations and screening from end-point structures. It does not
address defect and carrier concentrations, concerted migration or finite-temperature lattice dynamics. Like Δd, it fails for Mg
structure-level barriers, for which changes in coordination along the path control mobility[[rong2015]], and it is weak for sulfides;
it can become negative when end sites are destabilised by short contacts between mobile ions or on long hops, and it does not model
interstitial or vacant-site mechanisms. Further limitations concern the data. The development barriers come from a machine-learned
potential; Δd at the DFT transition state on LiTraj is evaluated in the unrelaxed framework; the literature barriers and the rebuilt
structures on which ESB is computed come from different calculations; the cross-ion test rests on heterogeneous barriers and only 36
K entries; and the structure-level barrier is the activation energy of the random-barrier model only in its low-temperature
limit[[dyre]]. The protocols are dated files kept with the project rather than entries in an external registry, so their timing rests
on these records; all of them are deposited with the code.</p>

<p>Three changes suggested by the post hoc analyses (a smaller steric weight, truncation of the steric sum after the two strongest
contacts, and a connected path search on a finer grid) are candidates for a revised specification. Each will be frozen and
registered before it is tested once, together with the current version and Δd, on DFT-NEB barriers not used in this work. In its
present form ESB is a fast, physically grounded prior for migration-barrier calculations rather than a predictor of macroscopic
conductivity.</p>
'''

METHODS = '''
<h3>Data sets</h3>
<p>Table 1 summarises the eight public data sets, and Supplementary Table {ST_files} lists every file with its size and SHA-256 checksum or
Git commit; none was edited. Every filter below was fixed before the corresponding descriptor was evaluated, and Supplementary
Table {ST_sizes} gives the sample size and resampling unit of every analysis.</p>

<p><i>UMA-NEB barriers (development and held-out test).</i> The figshare record of ref. [[saravanan]] (version 1, 17 June 2026;
doi:10.6084/m9.figshare.32221506) contains the seven climbing-image NEB images, and the energy of every image, of 3,195 paths in 383
ICSD structures computed with the UMA machine-learned potential[[uma]]. According to the Methods of ref. [[saravanan]], compounds with
one mobile-ion species (Li, Na, K or Mg) and one anion species were taken from the ICSD (October 2024 release), excluding binary
compounds; disordered structures were ordered by choosing the lowest-energy of 10,000 random configurations under the M3GNet
potential[[m3gnet]], and only frameworks whose mobile-ion sites percolate in two or three dimensions were kept. End points were relaxed
with the UMA-sm-OMat24 model to forces below 0.01 eV Å<sup>−1</sup>, five intermediate images were interpolated linearly and optimised
by CI-NEB to 0.05 eV Å<sup>−1</sup>, and runs with framework displacements above 1 Å, an end image above its neighbour or uneven image
spacing were discarded by the authors. The mobile species of a structure is the one under which it is listed in supplementary table
S1 of ref. [[saravanan]]; one structure listed under both Li and Na (ICSD 391258, 8 paths) was excluded. The migrating atom of a path
is the atom of the mobile species that moves furthest between the first and last image. Of the registered exclusions (barrier above
4 eV, hop longer than 7 Å, migrating atom closer than 0.8 Å to any atom in an intermediate image) only the last applied, to 8 Li
paths, leaving 3,179 paths in 382 structures: Li 1,198 paths in 175 structures, K 808 in 102, Na 622 in 67 and Mg 551 in 38. The
target is the kinetically resolved barrier <i>E</i><sub>KRA</sub> = <i>E</i><sub>TS</sub> − (<i>E</i><sub>IS</sub> +
<i>E</i><sub>FS</sub>)/2[[vanderven]], with <i>E</i><sub>TS</sub> the highest image energy (0.01–3.06 eV, median 0.85 eV). For
asymmetric hops the published <i>E</i><sub>KRA</sub> differs from ours, so comparisons with the authors' descriptor values are
restricted to the 209 structures whose barrier sets agree (the discovery subset, 822 paths). The structures were split into a
development split (295 structures, 1,999 paths: the discovery subset and a random half of the remaining structures) and a held-out
split (87 structures, 1,180 paths: Li 472, Na 286, K 291, Mg 131). From the supplementary tables of ref. [[saravanan]] we also use the
authors' path-level descriptor values (S1), the structure-level percolation barriers (S4), the element-specific first-neighbour
cut-offs (S5) and the 182 DFT-NEB reference paths (S6), over which the UMA barriers agree with DFT at ρ = 0.83.</p>

<p><i>LiTraj DFT-NEB barriers (independent test I).</i> The nebDFT2k set of LiTraj[[litraj]] (MIT licence) contains DFT (PBE)
climbing-image NEB barriers and trajectories for 1,681 Li vacancy hops in 867 Materials Project[[mp]] structures from 277 chemical
systems: 1,443 hops in 760 oxides, 83 in 39 sulfides, 77 in 45 halides, 54 in 9 nitrides and 24 in 14 mixed-anion compounds. Each
initial path was a linear interpolation between the two Li sites, preconditioned by a BVSE-NEB optimisation and then optimised by
CI-NEB with DFT; 1,253 trajectories have five images and 428 have seven. We use the published DFT barrier (field em; 0.01–6.67 eV,
median 0.54 eV) without recomputation and the published BVSE-NEB barrier of the same hops. ESB uses only the first and last frames of
the initial, pre-DFT path, so the framework is the unrelaxed host. All 1,681 hops were used.</p>

<p><i>Literature DFT-NEB barriers (independent test II).</i> The compilation of Devi et al.[[devi]] (Zenodo doi:10.5281/zenodo.17240095,
version V_1.0, CC BY 4.0) contains 621 DFT-NEB barriers from published battery studies, each with the relaxed initial and final
structures of the hop. Devi et al. took the barrier reported in each study (read from energy-profile plots where no value was
stated), keeping only studies that state the functional, the number of images and the supercell, and rebuilt every structure from the
Materials Project or the ICSD, relaxed it with GGA in VASP 6.1.2 (projector-augmented waves, 520 eV cut-off, forces below 0.03 eV
Å<sup>−1</sup>) and set up the hop as a vacancy hop in a supercell with at least 8 Å between periodic images of the migrating ion.
ESB is therefore computed on rebuilt structures, whereas each barrier comes from the original study. We excluded 13 entries (9 in which
other atoms move by 1.5 Å or more, 3 in which the migrating atom is not an intercalant, 1 whose destination is occupied) and, because
the specification defines charges and cut-offs only for Li, Na, K and Mg, 184 entries for other ions. The test set has 424 barriers
(Li 173, Na 108, Mg 107, K 36; 275 compositions; 0.00–8.77 eV, median 0.49 eV; 377 GGA, 37 GGA+U, 10 LDA). Of these, 412 come from
70 publications; the other 12 (6 Na, 6 Mg) carry the citation entry "SELF", which the source does not explain.</p>

<p><i>Screening pool.</i> The BVEL13k set of LiTraj[[litraj]] lists BVSE percolation barriers, computed by its authors with
BVlain[[bvlain]], for 12,807 ordered Li-containing Materials Project structures. Before any descriptor was computed we removed
compounds with redox-active transition metals (V, Cr, Mn, Fe, Co, Ni, Cu, Mo, Ru, Rh, Pd, Os, Ir, Pt, Au, Ag; 10,484 removed),
cells with more than 100 atoms (34) and cells with fewer than two Li (455), leaving 1,834 structures.</p>

<p><i>First-principles diffusion.</i> From the Materials Cloud archive of Kahle et al.[[kahle2020]] (doi:10.24435/materialscloud:vg-ya)
we extracted the 122 relaxed starting structures and 200 Li tracer diffusion coefficients from Born–Oppenheimer molecular dynamics
(PBE, Quantum ESPRESSO, SSSP efficiency pseudopotentials, Γ point, 1.45 fs time step, canonical ensemble with stochastic velocity
rescaling; 1000 K and, for diffusive structures, 750, 600 and 500 K). 121 structures have a value at 1000 K, 85 of them with
<i>D</i> &gt; 0.</p>

<p><i>Experimental conductivities.</i> The USMNet repository[[usmnet]] (commit 0ffadbc) contains 326 room-temperature conductivity
labels with 335 ordered CIFs supplied by its authors. We kept the 219 records with a valid ordered CIF, a point value (not one of 31
upper bounds), a traceable source and no evidence of extrapolation from high temperature, and removed nine more after checking the
original papers or auditing the labels. In the ordered CIFs, each Li involved in a Li–Li or Li–framework contact below 1.5 Å was moved,
without using any conductivity, to a free site of its own symmetry orbit; 124 structures needed no change, 48 were repaired and 47
could not be repaired (of the 219 structures). The 163 records with a usable structure form the experimental set (log σ from −10.1 to −1.8; 22 families with
at least two records). Doping series are families with at least three compositions, each with its own refined structure, spanning at
least 0.3 dex: eight series with 70 compositions, 43 of them in the argyrodite series. The OBELiX database[[obelix]] (commit 4eaac88)
provides 285 records with a refined CIF and a numeric room-temperature conductivity, in 87 families. Neither experimental set was used
to develop ESB.</p>

<p><i>Leakage control.</i> All ESB values use only end-point structures and formal charges; no NEB image or energy enters any
NEB-free descriptor. The parameters were chosen only on the UMA development split, and the data sets were first evaluated with the
frozen descriptor in the order of Table 1. Seventeen literature entries share a composition with UMA development structures, and 226
of the 1,834 screening structures also appear in nebDFT2k. LiTraj and the literature set were later reused in exploratory analyses,
so results labelled post hoc on these sets are not independent evidence.</p>

<h3>Pre-registration</h3>
<p>Each confirmatory analysis was specified, with its data, statistic, resampling scheme and decision rule, in a dated protocol file
written before the computation was run; results were appended to the same file afterwards[[nosek]]. The ESB specification v1.0
(parameters, references, path grid, charge assignment, combination rule and hashes of the code) was written down and hashed before
independent tests I and II and the screen. Table 2 lists every registered test with its outcome. Analyses not specified in advance
are labelled post hoc or exploratory. The protocols were not lodged with an external registry; they are included in the code
repository.</p>

<h3>ESB specification v1.0</h3>
<p>The input is an ordered crystal structure with integer occupancies, or the initial and final images of an NEB calculation, and
the mobile species <i>m</i> ∈ {Li, Na, K, Mg}.</p>
<ol class="steps">
<li><i>Charges.</i> Formal oxidation states are assigned from the composition: the first (most probable) charge-balanced assignment
of pymatgen's oxi_state_guesses[[pymatgen]], computed with an exact dynamic-programming re-implementation that returns the same
assignment; if none is found, each element takes its most common oxidation state. O, S, Se, Te, N, F, Cl, Br and I are anions;
every other element, including other mobile ions, is a cation. <i>q<sub>m</sub></i> is 1 for Li, Na and K and 2 for Mg.</li>
<li><i>Hops.</i> For NEB data, <b>x</b><sub>IS</sub> and <b>x</b><sub>FS</sub> are the positions, in the initial and final images,
of the mobile ion that moves furthest. For crystal structures, every pair of mobile-ion sites up to 7 Å apart, including periodic
images; hops whose end sites belong to the same pair of crystallographic orbits (spglib[[spglib]], tolerance 0.01 Å), whose lengths
agree to 0.001 Å and whose surroundings agree are computed once.</li>
<li><i>Framework.</i> The migrating ion, and in a crystal structure also the ion on the destination site, are removed (vacancy
mechanism). All other atoms keep their positions; nothing is relaxed. Atoms, with periodic images, within <i>L</i>/2 + 8 Å of the hop
midpoint are kept (<i>L</i>, hop length).</li>
<li><i>References.</i> For each element <i>e</i>, <i>d</i><sub>eq,<i>e</i></sub> is the mean of the distances from
<b>x</b><sub>IS</sub> and from <b>x</b><sub>FS</sub> to all atoms of <i>e</i> within the first-neighbour cut-off
<i>r</i><sub>c</sub>(<i>m</i>, <i>e</i>) of table S5 of ref. [[saravanan]] (both end sites pooled). Every atom of <i>e</i> uses
<i>d</i><sub>eq,<i>e</i></sub>; elements without a cut-off or without a neighbour inside it do not enter <i>E</i><sub>st</sub>.</li>
<li><i>Path grid.</i> With <b>u</b> the hop direction, <b>e</b><sub>1</sub> = <b>u</b> × <b>a</b>/|<b>u</b> × <b>a</b>| (<b>a</b>
the Cartesian <i>x</i> axis, or the <i>y</i> axis if |<i>u<sub>x</sub></i>| ≥ 0.9) and <b>e</b><sub>2</sub> = <b>u</b> ×
<b>e</b><sub>1</sub>, the straight hop is cut by seven planes at fractions 1/8, …, 7/8; on each plane <i>E</i> of equation (1) is
evaluated at 81 points, the straight-line point and the offsets <i>r</i>(cos <i>θ</i> <b>e</b><sub>1</sub> + sin <i>θ</i>
<b>e</b><sub>2</sub>) with <i>r</i> = 0.15, 0.30, …, 1.50 Å and <i>θ</i> = 0°, 45°, …, 315°. With the end sites this makes 569
evaluations.</li>
<li><i>Transition state.</i> On each plane the lowest value is taken; the bottleneck is the plane with the highest of these minima,
and its minimising point is <b>x</b><sub>TS</sub>. Any continuous path between the end sites crosses every plane, so with exact
minimisation over whole planes this max–min value would be a lower bound on the saddle energy of the best path; on the finite grid it
is an approximation obtained without an elastic band.</li>
<li><i>Barrier.</i> Δ<i>E</i><sub>ES</sub> = <i>E</i>(<b>x</b><sub>TS</sub>) − [<i>E</i>(<b>x</b><sub>IS</sub>) +
<i>E</i>(<b>x</b><sub>FS</sub>)]/2, in units of <i>e</i><sup>2</sup>/(4π<i>ε</i><sub>0</sub>·1 Å) = 14.40 eV (<i>λ</i> in the same
unit per Å<sup>2</sup>).</li>
<li><i>Structure level.</i> Hops are sorted by Δ<i>E</i><sub>ES</sub> and added one by one to a periodic union-find structure of the
mobile-ion sites that stores the lattice offset between each site and its cluster root; a hop that closes a loop with a non-zero net
offset adds a lattice vector to the cluster, and the network is three-dimensional once these vectors span rank 3.
Δ<i>E</i><sub>ES,3D</sub> is the barrier of the hop at which this first happens; structures that do not percolate within 7 Å are
flagged.</li>
</ol>
<p>The parameters were selected on the UMA development split from 48 combinations (<i>ℓ</i> ∈ {1.5, 2, 3} Å; end-site or
ionic-radius[[shannon]] references; <i>λ</i> ∈ {0, 0.1, 0.3, 1, 3, 10, 30, ∞}). Numerical checks: the local cut-off of step 3 is
exact for the steric part (no cut-off in table S5 exceeds 5.0 Å, while every omitted atom is more than 6.5 Å from every grid point)
and omits less than 1.4 × 10<sup>−10</sup> per unit charge of the electrostatic part. For the UMA paths our implementation generated
periodic images only for the 26 neighbouring cells, which leaves out some atoms within this radius in 536 of the 3,179 paths;
recomputing them with complete images changes Δ<i>E</i><sub>ES</sub> by at most 0.008 (ρ between versions above 0.99999), and all
other sets were computed with complete images. The 7 × 81 grid reproduces an earlier grid of 11 planes × 181 points with ρ = 0.998 over
all UMA paths; the earlier grid was used for the held-out evaluation, which was run before the specification was frozen, and with
the v1.0 grid every verdict of that evaluation is unchanged. Because the 81 points are not rotationally symmetric about <b>u</b>,
Δ<i>E</i><sub>ES</sub> depends weakly on the orientation of the input cell (median range of Δ<i>E</i><sub>ES,3D</sub> 0.009 over
five orientations of 159 structures).</p>

<h3>Distance-contraction descriptors</h3>
<p>With <i>c<sub>j</sub></i>(<b>x</b>) = max(0, <i>d</i><sub>eq,<i>j</i></sub> − <i>r<sub>j</sub></i>(<b>x</b>)), Δd(<b>x</b>) =
max<sub><i>e</i></sub>(<i>d</i><sub>eq,<i>e</i></sub> − <i>r</i><sub><i>e</i>,min</sub>(<b>x</b>)) is the largest contraction over
elements <i>e</i>, taken for the nearest atom of each element. Five forms are used. (a) NEB-TS Δd: the values of supplementary table
S1 of ref. [[saravanan]], computed by the authors at the highest-energy UMA-NEB image. (b) Straight-path Δd<sub>lin</sub>: the
framework is the initial NEB image without the migrating ion; the ion is placed at 21 equally spaced points on the straight line
between its sites (end points included); <i>d</i><sub>eq,<i>e</i></sub> is the mean distance from an end site to the atoms of
<i>e</i> within the cut-off of table S5, averaged over the two end sites; Δd<sub>lin</sub> is the largest Δd over the 21 points. On
the literature set Δd<sub>lin</sub> is evaluated at 49 points (fractions 0.02–0.98) with the references of step 4. (c) Screening Δd:
the NEB-free code of ref. [[saravanan]] interpolates each hop linearly into seven images, displaces the ion in each image along one
direction perpendicular to the hop (chosen from 360 trial directions) by up to 2.5 Å in steps of 0.05 Å, with the permitted range
growing linearly towards the middle image, and keeps the offset that minimises the largest contraction among neighbours within 5 Å;
of four such paths (two senses, cation neighbours only or all neighbours) it keeps the one with the smallest largest contraction and
evaluates Δd at its image of largest contraction. We used a bitwise-exact port of this code that is about 400 times faster, with
structures handled by pymatgen[[pymatgen]], and matched its hops to NEB paths by initial site and hop vector to within 0.3 Å (2,400
of 3,179 UMA paths, 842 of 1,180 held-out paths and 413 of 424 literature entries). (d) Structure-level Δd<sub>3D</sub>: in the same
code, hops up to 7 Å are added in order of increasing Δd until the mobile-ion sites percolate in three dimensions. (e) Δd at the
DFT-NEB transition state (LiTraj): the migrating ion is placed at its position in the highest-energy image of the DFT trajectory and
every other atom at its position in the first frame of the initial path, with the references of step 4; this approximates the
authors' definition, which uses the relaxed transition-state image.</p>

<h3>Bond-valence quantities</h3>
<p>The BVSE-NEB barriers of LiTraj and the BVSE percolation barriers of BVEL13k are used as published[[litraj]]. For USMNet we computed
the BVSE three-dimensional percolation barrier with BVlain 0.25.1[[bvlain]] (mobile ion Li<sup>+</sup>, formal oxidation states, 0.2 Å
grid, 10 Å cut-off). The NEB-free bond-valence path barrier (BVSE-path) of the registered comparison uses the energy of BVlain's
bvse_distribution with its defaults: for a probe ion at <b>x</b>, a Morse term ½<i>D</i><sub>0</sub>[(exp(<i>α</i>(<i>r</i><sub>min</sub>
− <i>r</i>)) − 1)<sup>2</sup> − 1] for every anion and a screened Coulomb term 14.4 <i>q<sub>m</sub>q<sub>j</sub></i>(<i>n<sub>m</sub>n<sub>j</sub></i>)<sup>−1/2</sup>
erfc(<i>r</i>/[<i>f</i>(<i>r</i><sub>c,<i>m</i></sub> + <i>r</i><sub>c,<i>j</i></sub>)])/<i>r</i> eV for every cation, summed over the 100
nearest framework atoms within 10 Å, with the softBV pair parameters (<i>r</i><sub>min</sub>, <i>α</i>, <i>D</i><sub>0</sub>) of
BVlain, principal quantum numbers <i>n</i>, ASE covalent radii <i>r</i><sub>c</sub>[[ase]] and <i>f</i> = 0.74. As in BVlain, all
atoms of the mobile species are removed from the framework, and the charges are those of step 1. The energy is evaluated at the 569
points of steps 5–7 and the barrier is formed as for ESB. Our point-wise implementation reproduces BVlain's own grid energies to
within 5 × 10<sup>−13</sup> eV on three test structures. Hops containing an anion without a pair parameter, or an element without a
principal quantum number, receive no value (12 literature entries). Two variants were registered as descriptive: the straight-line
point of each plane only, and the other mobile ions kept as Coulomb repulsors. The electrostatic quantity <i>E</i><sub>c</sub>(<b>x</b>)
= Σ<sub><i>j</i>∈cations</sub><i>q<sub>j</sub></i> erfc(<i>r<sub>j</sub></i>/<i>ℓ</i>)/<i>r<sub>j</sub></i> of the residual screen
(Supplementary Note 4) is evaluated at the 21 points of Δd<sub>lin</sub> as the maximum minus the mean of the two end points, with
<i>ℓ</i> = 2 Å.</p>

<h3>Analyses of the steric term</h3>
<p><i>Ladder.</i> At the NEB transition state, with the unrelaxed initial-state framework and the authors' mean end-site references,
six steric forms were computed: (1) Δd; (2) the linear sum over elements of the nearest-atom contraction; (3) the same squared; (4)
the linear sum over all atoms; (5) the squared sum over all atoms, <i>E</i><sub>st</sub>; (6) <i>E</i><sub>st</sub> minus its
end-site average. <i>Truncation.</i> Sorting the contractions of the atoms of each element at a point,
<i>c</i><sub><i>e</i>,(1)</sub> ≥ <i>c</i><sub><i>e</i>,(2)</sub> ≥ …, <i>S<sub>k</sub></i> = Σ<sub><i>e</i></sub>Σ<sub><i>j</i>≤<i>k</i></sub><i>c</i><sub><i>e</i>,(<i>j</i>)</sub><sup>2</sup>
for <i>k</i> = 1, 2, 3, 4, 6 and all, used in place of <i>E</i><sub>st</sub> with its own path search; the registered hypothesis used
the recovered fraction <i>R</i><sub>2</sub> = (ρ<sub><i>k</i>=2</sub> − ρ<sub><i>k</i>=1</sub>)/(ρ<sub>all</sub> −
ρ<sub><i>k</i>=1</sub>). <i>Multiplicity.</i> At <b>x</b><sub>TS</sub>, <i>C</i><sub>max</sub> = max<sub><i>j</i></sub> <i>c<sub>j</sub></i>
and <i>m</i> = Σ<sub><i>j</i></sub><i>c<sub>j</sub></i><sup>2</sup>/<i>C</i><sub>max</sub><sup>2</sup>, with the test statistic
ρ(barrier, <i>m</i> | <i>C</i><sub>max</sub>) and, in the follow-up, also the electrostatic part at <b>x</b><sub>TS</sub> and the hop
length as controls. <i>Stiffness refinement.</i> The steric weight of each anion contact was scaled by
|<i>z</i><sub>X</sub>|/<i>r</i><sub>ref</sub><sup>2</sup>, normalised on the development split without labels, with cation contacts
unchanged.</p>

<h3>Active-learning simulation</h3>
<p>Each NEB calculation reveals one known barrier; fast paths are those below 0.3 eV (LiTraj 372 of 1,681; UMA held-out Li 67 of 472).
Static strategies order paths by hop length, BVSE-NEB barrier (LiTraj only) or Δ<i>E</i><sub>ES</sub>. The active-learning strategy
starts with the 20 lowest-Δ<i>E</i><sub>ES</sub> paths and repeatedly fits a random forest of 200 trees (minimum leaf size 3, half of
the features tried at each split) to the revealed barriers, taking as the next batch of 20 the paths with the lowest mean minus one
standard deviation of the tree predictions; ten seeds were run. Its features are Δ<i>E</i><sub>ES</sub> and its variants (LiTraj: the
two parts, the rank combination with Δd and Δd at the ESB transition state; UMA: the two parts and four ablations), hop length,
transition-metal and chemistry indicators (LiTraj), and Δd<sub>lin</sub>, <i>E</i><sub>c,lin</sub>, the screening Δd and ion
indicators (UMA). The control uses the same learner without any ESB-derived feature and a random first batch. Random order is the mean
of 200 permutations. The outcome is the number of calculations, counted to the end of the batch, needed to find 90% of the fast paths;
Fig. 5 replays the registered runs with identical seeds and reproduces every registered count.</p>

<h3>Experimental analyses</h3>
<p>Within each doping series, the registered statistic is the mean over series of the Spearman correlation between
−Δ<i>E</i><sub>ES,3D</sub> and log σ, with a one-sided permutation test (10,000 permutations of the descriptor within each series);
a descriptor passes if the mean is at least 0.30 and at least six of the eight series are positive, and ESB exceeds Δd if the mean
difference is at least 0.15 and ESB is higher in at least six series. Within-family concordance is the fraction of within-family
pairs in which the lower descriptor value goes with the higher conductivity, ties counting one half, with a family bootstrap. The
Li–Li clash flag is 1 if any Li–Li distance in the ordered CIF is below 2 Å; the OBELiX partial-occupancy flag is 1 if any Li site of
the refined CIF has an occupancy below 0.99 or is shared with another species.</p>

<h3>Statistics</h3>
<p>Every statistic is computed within each mobile ion, and pooled values are ρ<sub>pool</sub> = Σ<sub><i>i</i></sub><i>n<sub>i</sub></i>ρ<sub><i>i</i></sub>/Σ<sub><i>i</i></sub><i>n<sub>i</sub></i>
over ions <i>i</i> with <i>n<sub>i</sub></i> paths; ρ is Spearman's rank correlation. Macro AUC-PR scores the classification of
low-barrier paths (below 0.5 eV for Li, Na and K and 1.5 eV for Mg, as in ref. [[saravanan]]) as 50 × [AP(low) + AP(high)], where AP is
the average precision with the descriptor ordered so that low values predict low barriers; a random ranking scores 50. A partial
Spearman correlation ρ(<i>x</i>, <i>y</i> | <i>z</i>) is the Pearson correlation of the residuals of the ranks of <i>x</i> and of
<i>y</i> after least-squares regression on an intercept and the ranks of the controls <i>z</i>. Cross-validated AUC-PR fits a logistic
regression to standardised descriptors in five folds grouped by structure. Intervals are 95% percentile intervals of a cluster
bootstrap[[davison]] that resamples whole structures (UMA), materials (LiTraj), compositions (literature set) or families
(experimental sets), with 2,000 or 5,000 draws as stated in Supplementary Table {ST_sizes}; proportions carry Wilson intervals[[wilson]].</p>

<h3>Computational cost and software</h3>
<p>For the median of three USMNet structures, ESB takes 4.0 s for all 560 hops up to 7 Å on one laptop CPU core, 1.4–2.9 times faster
than our accelerated port of the Δd code and 1–115 times faster than BVSE with BVlain (Supplementary Note 8); BVSE-path takes a median of 0.05–0.10 s per hop. All code is Python with NumPy, SciPy, pandas, scikit-learn, pymatgen[[pymatgen]], spglib[[spglib]] and ASE[[ase]].</p>

<h3>Use of AI assistance</h3>
<p><span class="todo">[Draft, to be adapted to the journal's policy:]</span> An AI assistant (Claude, Anthropic) was used to write and
run analysis code and to draft and edit the text, under the direction of the authors, who checked the analyses and the text and take
full responsibility for the content.</p>
'''

DATA_AV = '''<p>All data analysed are public: UMA-NEB structures and energies (figshare, doi:10.6084/m9.figshare.32221506, CC BY 4.0) and the
supplementary tables of ref. [[saravanan]]; LiTraj nebDFT2k and BVEL13k (github.com/AIRI-Institute/LiTraj, MIT); the literature
DFT-NEB compilation (Zenodo, doi:10.5281/zenodo.17240095, CC BY 4.0); the Kahle et al. molecular-dynamics archive (Materials Cloud,
doi:10.24435/materialscloud:vg-ya, CC BY 4.0); USMNet (github.com/menghaoyoung/USMNet, commit 0ffadbc, Apache-2.0); and OBELiX
(github.com/NRC-Mila/OBELiX, commit 4eaac88, CC BY 4.0). Supplementary Table {ST_files} lists every file with its checksum. The descriptor
values and result tables of every analysis are deposited with the code <span class="todo">[repository and DOI]</span>.</p>'''

CODE_AV = '''<p>The reference implementation of ESB v1.0, with a command-line tool that computes Δ<i>E</i><sub>ES</sub> for every hop and
Δ<i>E</i><sub>ES,3D</sub> from a CIF file, the hashed specification, all dated protocols, and the scripts that produce every number,
table and figure are available at <span class="todo">[GitHub URL; Zenodo DOI]</span> under the <span class="todo">[MIT]</span>
licence.</p>'''

ACK = '''<p><span class="todo">[Funding sources, or "This work received no specific funding."]</span> We thank the authors of the data
sets in Table 1 for making their data public.</p>'''

CONTRIB = '''<p>L.Z. conceived the study, designed the analyses, wrote the software, analysed the data and wrote the manuscript.
<span class="todo">[Add the contributions of co-authors, using initials.]</span></p>'''

COMPETING = '''<p>The authors declare no competing interests.</p>'''

LEGENDS = {
    1: ('What Δd discards and how ESB is computed.',
        '<b>a</b>–<b>c</b>, Schematic contacts of a mobile ion (blue). The dashed circle marks the equilibrium distance seen at the end '
        'sites; filled neighbours inside it are contracted. <b>a</b> and <b>b</b> have the same largest contraction and therefore the '
        'same Δd, but <b>b</b> has a second contact, which the squared sum Σ<i>c</i><sup>2</sup> registers. <b>a</b> and <b>c</b> have '
        'identical geometry, but in <b>c</b> the contracted neighbour is a highly charged cation, which only the electrostatic part '
        '<i>E</i><sub>el</sub> registers. <b>d</b>, Pair energy of a monovalent cation and a divalent anion (Coulomb attraction plus '
        'Born–Mayer repulsion with softness 0.30 Å, minimum at 2.0 Å; illustrative parameters) and its second-order expansion '
        '½<i>kc</i><sup>2</sup> about the equilibrium distance. <b>e</b>, <b>f</b>, ESB for a Li vacancy hop in '
        'Li<sub>6</sub>BeZrF<sub>12</sub> (ICSD 18004, UMA held-out split). <b>e</b>, Framework atoms within 1.8 Å of the plane that '
        'contains the hop and the predicted transition state <b>x</b><sub>TS</sub>, projected onto that plane, with the end sites '
        '(squares), the seven cross-sections (grey) and the lowest point of each (blue). <b>f</b>, <i>E</i> relative to the mean of '
        'the end sites at the straight-line point (dashed) and at the lowest point (solid) of each plane, with the electrostatic and '
        'weighted steric parts at the plane minima; Δ<i>E</i><sub>ES</sub> is the highest plane minimum.'),
    2: ('ESB against Δd and bond-valence barriers on three test sets.',
        '<b>a</b>, Spearman ρ with the 1,681 LiTraj DFT-NEB barriers (independent test I); filled symbols need only the crystal '
        'structure, open symbols an NEB. Intervals resample materials (5,000 draws). <b>b</b>, Literature DFT-NEB barriers '
        '(independent test II), per ion and pooled within ion: ESB, the NEB-free screening Δd of ref. [[saravanan]] and the NEB-free '
        'bond-valence path barrier (BVSE-path; 412 entries with bond-valence parameters); intervals resample compositions. <b>c</b>, '
        'UMA held-out split: ESB, the straight-path Δd<sub>lin</sub> and BVSE-path; intervals resample structures. ESB values in '
        '<b>c</b> use the v1.0 grid. Intervals in <b>b</b> (BVSE-path) and <b>c</b> are 2,000-draw cluster-bootstrap intervals of '
        'the single descriptor; the registered differences are given in the text.'),
    3: ('Simultaneously compressed contacts add up.',
        '<b>a</b>, Change in Spearman ρ when one ingredient of the steric scoring is changed at a time, all forms evaluated at the '
        'NEB transition state with the same unrelaxed framework and references (95% bootstrap intervals; structures for UMA, '
        'materials for LiTraj; 2,000 draws). <b>b</b>, Gain of the steric part over the Δd baseline of each set (Δd<sub>lin</sub> on '
        'the UMA held-out split, Δd at the DFT-NEB transition state on LiTraj) when the steric sum keeps only the <i>k</i> nearest '
        'atoms of each element. <b>c</b>, <b>d</b>, Registered test of bond multiplicity: paths binned by the quintile of the '
        'largest contraction <i>C</i><sub>max</sub> at the ESB transition state within each ion and split at the bin median of the '
        'number of compressed contacts <i>m</i>; points are mean within-ion barrier percentiles with 95% intervals.'),
    4: ('The two parts of ESB and their weights.',
        '<b>a</b>, Pooled within-ion Spearman ρ of the full ESB, its electrostatic and steric parts (each with its own path search) '
        'and the Δd baseline of each set (open symbols: Δd at an NEB transition state), with 95% cluster-bootstrap intervals. '
        '<b>b</b>, Post hoc scan of the steric weight <i>λ</i> at the frozen screening length; the dashed line marks v1.0. '
        '<b>c</b>, Transfer of re-tuned parameters: pooled within-ion ρ on each evaluation set for the parameters that are best on '
        'each source set (LiTraj and literature diagonals are in-sample; the UMA row is tuned on the development split).'),
    5: ('ESB as a prior for NEB campaigns.',
        '<b>a</b>, <b>b</b>, Share of fast paths (below 0.3 eV) found against the number of NEB calculations, for LiTraj and the UMA '
        'held-out Li paths. Active-learning curves are medians of ten seeds with their range (shaded); random order is the mean of 200 '
        'permutations; the dotted line marks 90%. The curves replay the registered simulation with identical seeds. <b>c</b>, Static '
        'ranking on the UMA held-out split: share of low-barrier paths found when NEB is run only on the top-ranked fraction of '
        'paths, averaged over the four ions (registered evaluation, original 11 × 181 grid).'),
    6: ('ESB and experimental conductivities.',
        '<b>a</b>, Within-series Spearman ρ between the structure-level descriptors (sign chosen so that a low barrier predicts a '
        'high conductivity) and the room-temperature conductivity in the eight registered USMNet doping series (number of '
        'compositions in brackets). <b>b</b>, Structure-level ESB against log σ for the 155 USMNet records with a finite value, '
        'coloured by whether the ordered CIF contains a Li–Li contact below 2 Å; ρ values in the panel use all 163 records for the '
        'clash flag.'),
}

TABLE1 = '''<table class="t1"><thead><tr><th>Data set</th><th>Source</th><th>Target</th><th>Used</th><th>Role (order of first evaluation)</th></tr></thead><tbody>
<tr><td>UMA-NEB, development split</td><td rowspan="2">Saravanan et al.[[saravanan]]; figshare, CC BY 4.0</td><td rowspan="2">UMA CI-NEB barrier</td><td>1,999 paths, 295 structures</td><td>parameter selection</td></tr>
<tr><td>UMA-NEB, held-out split</td><td>1,180 paths, 87 structures</td><td>held-out test (1)</td></tr>
<tr><td>Kahle FPMD</td><td>Kahle et al.[[kahle2020]]; Materials Cloud, CC BY 4.0</td><td>DFT-MD <i>D</i><sub>Li</sub>(1000 K)</td><td>121 structures (85 with <i>D</i> &gt; 0)</td><td>transport test (2)</td></tr>
<tr><td>LiTraj nebDFT2k</td><td>Dembitskiy et al.[[litraj]]; MIT</td><td>DFT (PBE) CI-NEB barrier</td><td>1,681 Li hops, 867 structures</td><td>independent test I (3)</td></tr>
<tr><td>LiTraj BVEL13k</td><td>Dembitskiy et al.[[litraj]]; MIT</td><td>BVSE percolation barrier</td><td>1,834 structures</td><td>screening pool (4)</td></tr>
<tr><td>Literature DFT-NEB</td><td>Devi et al.[[devi]]; Zenodo, CC BY 4.0</td><td>published DFT-NEB barrier</td><td>424 barriers (Li 173, Na 108, Mg 107, K 36)</td><td>independent test II (5)</td></tr>
<tr><td>USMNet</td><td>Liu et al.[[usmnet]]; GitHub, Apache-2.0</td><td>measured σ(RT), <i>E</i><sub>a</sub></td><td>163 records</td><td>experimental scope (6)</td></tr>
<tr><td>OBELiX</td><td>Therrien et al.[[obelix]]; GitHub, CC BY 4.0</td><td>measured σ(RT)</td><td>285 records</td><td>disorder baseline (7)</td></tr>
</tbody></table>'''
TABLE1_CAP = ('Data sets.', 'The ESB parameters were selected on the development split only and frozen before the held-out split was '
              'evaluated; the specification v1.0 was hashed before tests I and II and the screen. Sizes as released, file checksums '
              'and the sample size of every analysis are given in Supplementary Tables {ST_files} and {ST_sizes}.')

TABLE2_ROWS = [
    # (data, test, registered criterion, outcome, verdict)
    ('UMA held-out', 'ESB versus the screening Δd', 'AUC-PR gain ≥ 5 and positive Δρ interval in ≥ 3 ions', '4 of 4 ions', 'passed'),
    ('UMA held-out', 'Δd at the ESB transition state; rank combination', 'positive Δρ interval in ≥ 3 ions; combination better than ESB', 'Li only; no ion', 'not passed'),
    ('UMA confirmation', 'cation Coulomb term beyond Δd', 'partial ρ &gt; 0 and AUC-PR gain ≥ 2 in ≥ 3 ions', '4 of 4 ions', 'passed'),
    ('S4 percolation', 'Δ<i>E</i><sub>ES,3D</sub> versus Δd<sub>3D</sub> (100 structures)', 'positive Δρ interval', '+0.08 [−0.11, 0.25]', 'not passed'),
    ('Kahle FPMD', '|ρ| with log <i>D</i>(1000 K) versus Δd<sub>3D</sub>', 'positive difference interval', '−0.02 [−0.13, 0.11]', 'not passed'),
    ('LiTraj (test I)', 'ESB versus Δd at the DFT transition state', 'positive Δρ interval', '+0.12 [0.07, 0.17]', 'passed'),
    ('LiTraj (test I)', 'rank combination versus Δd at the DFT transition state', 'positive Δρ interval', '+0.11 [0.07, 0.15]', 'passed'),
    ('LiTraj (test I)', 'ESB versus BVSE-NEB barrier', 'Δρ interval not below 0', '−0.05 [−0.08, −0.01]', 'not passed'),
    ('Literature (test II)', 'ESB versus the screening Δd; per ion; versus hop length', 'positive pooled Δρ; ρ &gt; 0 in ≥ 3 ions; positive Δρ', '+0.23 [0.13, 0.33]; 3 of 4; +0.39 [0.27, 0.50]', 'passed'),
    ('UMA held-out; LiTraj', 'squared steric sum versus Δd at the NEB transition state', 'positive Δρ interval on both', '+0.11 [0.06, 0.16]; +0.02 [−0.00, 0.04]', 'not passed'),
    ('UMA held-out; LiTraj', 'second neighbour carries the rest (truncation)', '<i>R</i><sub>2</sub> criterion in every ion', 'mean met; Mg 0.55', 'not passed'),
    ('UMA held-out; LiTraj; literature', 'bond multiplicity ρ(barrier, <i>m</i> | <i>C</i><sub>max</sub>)', 'positive interval on ≥ 2 of 3 sets', '3 of 3; with <i>E</i><sub>el</sub> and hop length 2 of 3', 'passed'),
    ('UMA development', 'element-specific steric stiffness', 'Δρ interval above 0', '−0.000 [−0.012, +0.010]', 'not passed'),
    ('LiTraj; UMA held-out Li', 'active learning (find 90% of fast paths)', 'four criteria D1–D4 per pool', 'D3, D4 met in both; D1, D2 in one each', 'mixed'),
    ('USMNet series', 'ESB within doping series; ESB versus Δd', 'mean ρ ≥ 0.30, ≥ 6 of 8 positive; Δρ ≥ 0.15, higher in ≥ 6', '0.56, 7 of 8; +0.23, 6 of 8', 'passed'),
    ('USMNet families', 'ESB versus Δd within families', 'equivalence or superiority rule', 'neither', 'not passed'),
    ('USMNet', 'ESB and measured <i>E</i><sub>a</sub> (clash-free)', 'ρ ≥ 0.30, lower bound &gt; 0, above BVSE', '0.15 [−0.15, 0.38]', 'not passed'),
    ('UMA held-out', 'ESB versus BVSE-path', 'positive / negative Δρ interval', '{uma_d}', '{uma_v}'),
    ('Literature (test II)', 'ESB versus BVSE-path', 'positive / negative Δρ interval', '{lit_d}', '{lit_v}'),
    ('LiTraj (test I)', 'ESB versus BVSE-path', 'positive / negative Δρ interval', 'pending', 'pending'),
]
TABLE2_CAP = ('Registered tests and their outcomes.', 'Every confirmatory test, with the criterion written in its dated protocol '
              'before the computation. Bracketed values are 95% cluster-bootstrap intervals of the difference in Spearman ρ (ESB minus '
              'comparator) or of the statistic itself. Active-learning criteria: D1, static ESB order needs ≤ 0.7 times the random '
              'count; D2, fewer than hop length; D3, active learning ≤ 0.9 times the static ESB count; D4, fewer than active learning '
              'without ESB. For ESB versus BVSE-path, "tie" means that the interval contains zero. Details of the tests that did not '
              'pass are given in Supplementary Note 11.')
