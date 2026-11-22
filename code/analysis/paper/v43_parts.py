"""Paper version 4.3 (2026-11-18): corrections and submission-readiness edits on top of v4.2.

Applied by build_paper.py after v42_parts.patch42 and its reference renumbering. Every replacement must match the
rendered v4.2 HTML exactly once. Changes:
  * Section 4.1 grid disclosure: the registered held-out evaluation used the round-15 grid (11 x 181); v1.0 values
    (experiments/paper_checks43/section41_v10.json, src/paper_checks43.py) are stated where they change a verdict.
  * Table 13 caption: "Rest of pool" excludes the 335 non-percolating structures (src/screen21_eval.py, rest = rank > 10%).
  * Section 6.1: sign of the Coulomb term (signed charges) and |z_X| in the stiffness; expansion stated as leading order.
  * Section 3.2: the original lambda grid listed; screening length renamed from rho to l (rho is Spearman's rho).
  * Algorithm 1 step 5: exact construction of e1, e2 and the orientation sensitivity (experiments/twoscale38).
  * Section 3.5: macro AUC-PR defined; what "pre-registered" means here.
  * Abstract: the literature comparison is on the 413 entries with a screening value.
  * Section 6 intro: no reference to internal manuscript versions.
  * References: DOIs for every journal article (two wrong DOIs corrected), 17 references added; all checked against
    Crossref (or arXiv for UMA) on 2026-11-18.
  * Declarations section (author contributions, competing interests, funding, use of AI tools): drafts in brackets for
    the author to confirm.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT/'experiments'


def _f2(x): return f'{x:.2f}'.replace('-', '−')
def _ci(a, b, f='{:.2f}'): return '[' + (f.format(a) + ', ' + f.format(b)).replace('-', '−') + ']'


def numbers():
    s = json.loads((EXP/'paper_checks43/section41_v10.json').read_text())
    o, v = s['round15_11x181'], s['v1.0_7x81']
    assert round(s['rho(round-15 grid, v1.0) all paths'], 3) == 0.998
    li = v['Li']
    other_rho = max(abs(v[i]['fin_rho'] - o[i]['fin_rho']) for i in ['Na', 'K', 'Mg'])
    other_auc = max(abs(v[i]['fin_auc'] - o[i]['fin_auc']) for i in ['Na', 'K', 'Mg'])
    # verdicts that must not change for the other ions (sign of the interval bounds)
    for i in ['Na', 'K', 'Mg']:
        assert (o[i]['fin_rho_ci'][0] > 0) == (v[i]['fin_rho_ci'][0] > 0), i
        assert (o[i]['fin_auc_ci'][0] > 0) == (v[i]['fin_auc_ci'][0] > 0), i
        assert (o[i]['disc_rho_ci'][0] > 0) == (v[i]['disc_rho_ci'][0] > 0), i
    assert o['Li']['fin_rho_ci'][0] > 0 >= li['fin_rho_ci'][0] and o['Li']['fin_auc_ci'][0] > 0 >= li['fin_auc_ci'][0]
    assert v['disc_mean_auc'] > 79.8                                          # still ranks first in Table 4 (Δd NEB 79.8)
    rec = sorted(round(100*v[i]['top_half_recovery']) for i in ['Li', 'Na', 'K', 'Mg'])
    g = list(csv_rows(EXP/'screen21/group_summary.csv'))
    rest = [r for r in g if r['group'].startswith('rest of pool')][0]; whole = [r for r in g if r['group'] == 'whole pool'][0]
    assert int(rest['n']) == 1350 and int(whole['n']) == 1834
    t38 = json.loads((EXP/'twoscale38/results.json').read_text())
    spread = t38['orientation spread of ESB (median over records of max-min across 5 orientations, finite only)']
    c0, c0v11 = t38['C by level']['ESB']['L0'], t38['C by level']['ESB_v11']['L0']
    assert t38['n records'] == 159
    return dict(li_rho=_f2(li['fin_rho']), li_rho_dl=_f2(li['fin_rho_dl']), li_rci=_ci(*li['fin_rho_ci']),
                li_auc=f"{li['fin_auc']:.1f}", li_auc_dl=f"{li['fin_auc_dl']:.1f}", li_aci=_ci(*li['fin_auc_ci'], f='{:.1f}'),
                other_rho=f'{other_rho:.3f}', other_auc=f'{other_auc:.1f}', rec=f'{rec[0]}–{rec[-1]}%',
                disc_mean=f"{v['disc_mean_auc']:.1f}", spread=f'{spread:.3f}', c0=f'{c0:.3f}', c0v11=f'{c0v11:.3f}')


def csv_rows(p):
    import csv
    with open(p, encoding='utf-8') as f: yield from csv.DictReader(f)


# --------------------------------------------------------------------------------------------- new references
# temporary numbers 101+; build_paper renumbers by first citation afterwards
NEWREFS = {
    101: 'J. C. Bachman, S. Muy, A. Grimaud, H.-H. Chang, N. Pour, S. F. Lux, O. Paschos, F. Maglia, S. Lupart, P. Lamp, L. Giordano, Y. Shao-Horn, Inorganic solid-state electrolytes for lithium batteries: mechanisms and properties governing ion conduction, <i>Chem. Rev.</i> 116 (2016) 140–162, doi:10.1021/acs.chemrev.5b00563.',
    102: 'T. Famprikis, P. Canepa, J. A. Dawson, M. S. Islam, C. Masquelier, Fundamentals of inorganic solid-state electrolytes for batteries, <i>Nat. Mater.</i> 18 (2019) 1278–1291, doi:10.1038/s41563-019-0431-3.',
    103: 'A. D. Sendek, Q. Yang, E. D. Cubuk, K.-A. N. Duerloo, Y. Cui, E. J. Reed, Holistic computational structure screening of more than 12 000 candidates for solid lithium-ion conductor materials, <i>Energy Environ. Sci.</i> 10 (2017) 306–320, doi:10.1039/C6EE02697D.',
    104: 'S. Muy, J. Voss, R. Schlem, R. Koerver, S. J. Sedlmaier, F. Maglia, P. Lamp, W. G. Zeier, Y. Shao-Horn, High-throughput screening of solid-state Li-ion conductors using lattice-dynamics descriptors, <i>iScience</i> 16 (2019) 270–282, doi:10.1016/j.isci.2019.05.036.',
    105: 'Y. Zhang, X. He, Z. Chen, Q. Bai, A. M. Nolan, C. A. Roberts, D. Banerjee, T. Matsunaga, Y. Mo, C. Ling, Unsupervised discovery of solid-state lithium ion conductors, <i>Nat. Commun.</i> 10 (2019) 5260, doi:10.1038/s41467-019-13214-1.',
    106: 'S. Adams, R. P. Rao, High power lithium ion battery materials by computational design, <i>Phys. Status Solidi A</i> 208 (2011) 1746–1753, doi:10.1002/pssa.201001116.',
    107: 'M. Avdeev, M. Sale, S. Adams, R. P. Rao, Screening of the alkali-metal ion containing materials from the Inorganic Crystal Structure Database (ICSD) for high ionic conductivity pathways using the bond valence method, <i>Solid State Ionics</i> 225 (2012) 43–46, doi:10.1016/j.ssi.2012.02.014.',
    108: 'Z. Rong, D. Kitchaev, P. Canepa, W. Huang, G. Ceder, An efficient algorithm for finding the minimum energy path for cation migration in ionic materials, <i>J. Chem. Phys.</i> 145 (2016) 074112, doi:10.1063/1.4960790.',
    109: 'D. Wolf, P. Keblinski, S. R. Phillpot, J. Eggebrecht, Exact method for the simulation of Coulombic systems by spherically truncated, pairwise r<sup>−1</sup> summation, <i>J. Chem. Phys.</i> 110 (1999) 8254–8282, doi:10.1063/1.478738.',
    110: 'B. M. Wood, M. Dzamba, X. Fu, M. Gao, M. Shuaibi, L. Barroso-Luque, K. Abdelmaqsoud, V. Gharakhanyan, J. R. Kitchin et al., UMA: a family of universal models for atoms, arXiv:2506.23971 (2025).',
    111: 'R. D. Shannon, Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides, <i>Acta Cryst. A</i> 32 (1976) 751–767, doi:10.1107/S0567739476001551.',
    112: 'A. Togo, K. Shinohara, I. Tanaka, Spglib: a software library for crystal symmetry search, <i>Sci. Technol. Adv. Mater. Methods</i> 4 (2024) 2384822, doi:10.1080/27660400.2024.2384822.',
    113: 'L. Breiman, Random forests, <i>Mach. Learn.</i> 45 (2001) 5–32, doi:10.1023/A:1010933404324.',
    114: 'M. A. Kraft, S. P. Culver, M. Calderon, F. Böcher, T. Krauskopf, A. Senyshyn, C. Dietrich, A. Zevalkink, J. Janek, W. G. Zeier, Influence of lattice polarizability on the ionic conductivity in the lithium superionic argyrodites Li<sub>6</sub>PS<sub>5</sub>X (X = Cl, Br, I), <i>J. Am. Chem. Soc.</i> 139 (2017) 10909–10918, doi:10.1021/jacs.7b06327.',
    115: 'Z. Rong, R. Malik, P. Canepa, G. Sai Gautam, M. Liu, A. Jain, K. Persson, G. Ceder, Materials design rules for multivalent ion mobility in intercalation structures, <i>Chem. Mater.</i> 27 (2015) 6016–6021, doi:10.1021/acs.chemmater.5b02342.',
    116: 'C. J. Hargreaves, M. W. Gaultois, L. M. Daniels, E. J. Watts, V. A. Kurlin, M. Moran, Y. Dang, R. Morris, A. Morscher, K. Thompson, M. A. Wright, B.-E. Prasad, F. Blanc, C. M. Collins et al., A database of experimentally measured lithium solid electrolyte conductivities evaluated with machine learning, <i>npj Comput. Mater.</i> 9 (2023) 9, doi:10.1038/s41524-022-00951-z.',
    117: 'E. B. Wilson, Probable inference, the law of succession, and statistical inference, <i>J. Am. Stat. Assoc.</i> 22 (1927) 209–212, doi:10.1080/01621459.1927.10502953.',
}
# DOIs for existing entries (journal, volume and pages already in the entries were checked against Crossref)
DOI_ADD = [
    ('<i>Acta Cryst. B</i> 75 (2019) 18–33.', '<i>Acta Cryst. B</i> 75 (2019) 18–33, doi:10.1107/S2052520618015718.'),
    ('<i>Nat. Mater.</i> 14 (2015) 1026–1031.', '<i>Nat. Mater.</i> 14 (2015) 1026–1031, doi:10.1038/nmat4369.'),
    ('<i>Nat. Commun.</i> 8 (2017) 15893.', '<i>Nat. Commun.</i> 8 (2017) 15893, doi:10.1038/ncomms15893.'),
    ('<i>Science</i> 378 (2022) 1320–1324.', '<i>Science</i> 378 (2022) 1320–1324, doi:10.1126/science.abq1346.'),
    ('<i>Adv. Mater.</i> (2026), doi:10.1002/adma.75410;', '<i>Adv. Mater.</i> (2026) e75410, doi:10.1002/adma.75410;'),
    ('<i>J. Chem. Phys.</i> 113 (2000) 9901–9904.', '<i>J. Chem. Phys.</i> 113 (2000) 9901–9904, doi:10.1063/1.1329672.'),
    ('<i>Phys. Rev. B</i> 64 (2001) 184307.', '<i>Phys. Rev. B</i> 64 (2001) 184307, doi:10.1103/PhysRevB.64.184307.'),
    ('<i>Comput. Mater. Sci.</i> 68 (2013) 314–319.', '<i>Comput. Mater. Sci.</i> 68 (2013) 314–319, doi:10.1016/j.commatsci.2012.10.028.'),
    ('<i>Z. Phys.</i> 75 (1932) 1–18.', '<i>Z. Phys.</i> 75 (1932) 1–18, doi:10.1007/BF01340511.'),
    ('<i>J. Appl. Phys.</i> 64 (1988) 2456–2468.', '<i>J. Appl. Phys.</i> 64 (1988) 2456–2468, doi:10.1063/1.341681.'),
    ('<i>npj Comput. Mater.</i> 5 (2019) 21.', '<i>npj Comput. Mater.</i> 5 (2019) 21, doi:10.1038/s41524-019-0153-8.'),
    ('<i>Nat. Mater.</i> 21 (2022) 924–931.', '<i>Nat. Mater.</i> 21 (2022) 924–931, doi:10.1038/s41563-022-01222-4.'),
]

DECL = '''<h2>Declarations</h2>
<p><b>Author contributions.</b> [Draft, to be completed by the author: L. Zheng conceived the study, designed the analyses, wrote the software, analysed the data and wrote the manuscript. Add the contributions of any co-authors or supervisor.]</p>
<p><b>Competing interests.</b> [Draft, to be confirmed: the author declares no competing interests.]</p>
<p><b>Funding.</b> [To be completed: funding sources, or “This work received no specific funding.”]</p>
<p><b>Use of AI tools.</b> [Draft, to be adapted to the policy of the target journal: an AI assistant (Claude, Anthropic) was used to write and run analysis code and to draft and edit the text, under the direction of the author, who checked the analyses and the text and takes full responsibility for the content.]</p>
<p><b>Acknowledgements.</b> [To be completed.] The data-set authors listed in Table 1 are thanked for making their data public.</p>

'''


def patch43(h):
    N = numbers(); R = []
    # front matter
    R.append(('Preprint draft, version 4.2 — not peer reviewed. Confirmatory analyses were pre-registered; post hoc analyses are labelled as such.',
              'Preprint draft, version 4.3 — not peer reviewed. Confirmatory analyses were pre-registered in dated internal protocols (Section 3.5); post hoc analyses are labelled as such.'))
    R.append(('and on 424 literature DFT-NEB barriers for Li, Na, K and Mg (0.41 versus 0.18);',
              'and on 424 literature DFT-NEB barriers for Li, Na, K and Mg (0.41 versus 0.18 on the 413 entries with a screening Δd);'))
    # introduction: background and screening references; frozen-host path finders
    R.append(('<p>Fast screening of solid-state ionic conductors relies on structural descriptors that rank migration barriers without explicit transition-state searches.',
              '<p>Fast screening of solid-state ionic conductors [101, 102] relies on descriptors computed from the crystal structure [103, 104, 105], and in particular on descriptors that rank migration barriers without explicit transition-state searches.'))
    R.append(('bond-valence site energies (BVSE) [1] are physically grounded', 'bond-valence site energies (BVSE) [1, 106, 107] are physically grounded'))
    R.append(('finite-size ion models evaluate the DFT electrostatic potential along an elastic band [10]; ',
              'finite-size ion models evaluate the DFT electrostatic potential along an elastic band [10]; path finders locate the migration path on the electrostatic potential or charge density of the host before an NEB is run [108]; '))
    # data
    R.append(('relaxed with the UMA machine-learned interatomic potential, and', 'relaxed with the UMA machine-learned interatomic potential [110], and'))
    # methods: screening length rho -> l, lambda grid, Ewald/Wolf kernel, Shannon radii
    R.append(('erfc(r<sub>j</sub>/ρ)/r<sub>j</sub> uses formal', 'erfc(r<sub>j</sub>/ℓ)/r<sub>j</sub> uses formal'))
    R.append(('erfc(r<sub>j</sub>/ρ) / r<sub>j</sub>,</div>', 'erfc(r<sub>j</sub>/ℓ) / r<sub>j</sub>,</div>'))
    R.append(('r<sub>j</sub> its distance from x and ρ a screening length; ',
              'r<sub>j</sub> its distance from x and ℓ a screening length (the erfc kernel is the real-space part of Ewald and Wolf summation [109]); '))
    R.append(('ESB has two: the screening length ρ and the steric weight λ. Both were selected on the UMA development split from 48 combinations (ρ ∈ {1.5, 2, 3} Å; end-site or ionic-radius references; λ ∈ {0 … ∞}) and frozen at ρ = 1.5 Å,',
              'ESB has two: the screening length ℓ and the steric weight λ. Both were selected on the UMA development split from 48 combinations (ℓ ∈ {1.5, 2, 3} Å; end-site or ionic-radius [111] references; λ ∈ {0, 0.1, 0.3, 1, 3, 10, 30, ∞}) and frozen at ℓ = 1.5 Å,'))
    R.append(('(spglib through pymatgen, tolerance 0.01 Å)', '(spglib [112] through pymatgen, tolerance 0.01 Å)'))
    R.append(('Let u be the hop direction and e<sub>1</sub>, e<sub>2</sub> two unit vectors orthogonal to u and to each other.',
              'Let u be the hop direction, e<sub>1</sub> = u × a/|u × a| with a the Cartesian x axis of the input coordinates (the y axis if |u<sub>x</sub>| ≥ 0.9), and e<sub>2</sub> = u × e<sub>1</sub>.'))
    cl = json.loads((EXP/'paper_checks43/uma_cloud_summary.json').read_text())
    assert cl['spearman(ESB_pm1, ESB_full)'] > 0.99999 and cl['max |ESB_full - ESB_pm1|'] < 0.008 and cl['min distance missing atom to any grid point (lower bound, A)'] > 2.8
    R.append(('for the electrostatic part each omitted cation contributes less than 1.4 × 10<sup>−10</sup> per unit charge.',
              'for the electrostatic part each omitted cation contributes less than 1.4 × 10<sup>−10</sup> per unit charge. '
              f'For the UMA paths our implementation generated periodic images only for the 26 neighbouring cells, which leaves out some atoms inside this radius in {cl["paths missing atoms with +-1 images"]} of the {cl["n paths"]:,} paths (none closer than 2.8 Å to a grid point); '
              'recomputing these barriers with complete images changes ΔE<sub>ES</sub> by at most 0.008 (Spearman ρ between the two versions above 0.99999). LiTraj, the literature set and all crystal structures were computed with complete images.'))
    R.append(('The 7 × 81 grid reproduces an earlier, finer grid of 11 planes × 181 points with Spearman ρ = 0.998 over all 3,179 UMA paths.',
              'The 7 × 81 grid reproduces an earlier, finer grid of 11 planes × 181 points with Spearman ρ = 0.998 over all 3,179 UMA paths; the finer grid was used for the held-out evaluation of Section 4.1, which was run before the specification was frozen. '
              f'Because the 81 points are not rotationally symmetric about u, ΔE<sub>ES</sub> depends weakly on the orientation of the input cell: over five orientations of 159 USMNet structures the median range of ΔE<sub>ES,3D</sub> is {N["spread"]}, and averaging over the orientations changes the within-family concordance of Section 6.4 only from {N["c0"]} to {N["c0v11"]}.'))
    # statistics: AUC-PR definition, Wilson, pre-registration
    R.append(('macro-averaged AUC-PR for low-barrier classification (0.5 eV for Li/Na/K and 1.5 eV for Mg, as in Ref. [5]),',
              'macro-averaged AUC-PR for low-barrier classification (0.5 eV for Li/Na/K and 1.5 eV for Mg, as in Ref. [5]; the mean of the average precision of the low- and the high-barrier class, multiplied by 100, so that a random ranking scores 50),'))
    R.append(('Proportions carry Wilson intervals.</p>',
              'Proportions carry Wilson intervals [117].</p>\n<p><b>Pre-registration.</b> Each confirmatory analysis was specified, with its data, statistic and decision rule, in a dated protocol file written before the computation was run; the results were appended to the same file afterwards. The protocols were kept with the project files and were not lodged with an external registry, so their timing rests on these records; all protocols are included in the code repository. Analyses not specified in advance are labelled post hoc or exploratory.</p>'))
    # results 4.1: grid disclosure
    R.append(('<p>Section 4 reports the frozen specification v1.0. ',
              '<p>Sections 4.2–4.7 report the frozen specification v1.0. Section 4.1 reports the registered held-out evaluation, which was run before the specification was frozen and used the original grid of 11 planes × 181 points (Section 3.2); with the v1.0 grid every verdict of Section 4.1 is unchanged except that the Li intervals of Table 2 reach zero (caption of Table 2), ΔE<sub>ES</sub> still ranks first in Table 4 (mean AUC-PR '
              + N['disc_mean'] + ') and the top half of the ranking recovers ' + N['rec'] + ' of low-barrier paths. Tables 12, 14 and C1 use v1.0 throughout. '))
    R.append(('the ρ difference is significant for Li, K and Mg and the AUC-PR difference for Li and Mg.',
              'the ρ difference is significant for Li, K and Mg and the AUC-PR difference for Li and Mg, although for Li both intervals reach zero with the v1.0 grid.'))
    R.append(('Intervals are 95% structure-bootstrap intervals of the difference (ΔE<sub>ES</sub> minus Δd).</div>',
              'Intervals are 95% structure-bootstrap intervals of the difference (ΔE<sub>ES</sub> minus Δd). Values from the registered evaluation with the original 11 × 181 grid (Section 4); with the v1.0 grid the Li row reads '
              f'{N["li_rho"]} / {N["li_rho_dl"]}, {N["li_rci"]}, {N["li_auc"]} / {N["li_auc_dl"]}, {N["li_aci"]}, and the other rows change by at most {N["other_rho"]} in ρ and {N["other_auc"]} in AUC-PR.</div>'))
    # Table 13 caption
    R.append(('BVEL13k screen. "Rest of pool" includes the 335 structures without a 3D network within 7 Å.</div>',
              'BVEL13k screen. "Rest of pool" is the 1,350 structures with a 3D network outside the ΔE<sub>ES</sub> top 10%; the 335 structures without a 3D Li network within 7 Å are counted only in the whole pool.</div>'))
    # Section 6
    R.append(('<p>This section adds four analyses made after version 3 of this work:', '<p>This section adds four analyses made after the tests of Sections 4 and 5:'))
    R.append(('φ<sub>j</sub>(r) = −z<sub>m</sub>z<sub>j</sub>e<sup>2</sup>/(4πε<sub>0</sub>r) + A<sub>j</sub>e<sup>−r/b</sup>.',
              'φ<sub>j</sub>(r) = z<sub>m</sub>z<sub>j</sub>e<sup>2</sup>/(4πε<sub>0</sub>r) + A<sub>j</sub>e<sup>−r/b</sup>, with signed charges z.'))
    R.append(('for an anion this is the bond stiffness, k = (z<sub>m</sub>z<sub>X</sub>e<sup>2</sup>/(4πε<sub>0</sub>r<sub>0</sub><sup>2</sup>))(1/b − 2/r<sub>0</sub>).',
              'for an anion X at the minimum r<sub>0</sub> of its pair potential this is the bond stiffness, k = (z<sub>m</sub>|z<sub>X</sub>|e<sup>2</sup>/(4πε<sub>0</sub>r<sub>0</sub><sup>2</sup>))(1/b − 2/r<sub>0</sub>).'))
    R.append(('With a common stiffness this is exactly E<sub>st</sub> of Section 3.2.',
              'With a common stiffness this has the form of E<sub>st</sub> of Section 3.2. The expansion is of leading order only: the first-order terms cancel because the net force on the mobile ion vanishes at its site, but at the bottleneck the ion is far from that site; moreover E<sub>st</sub> keeps only contracted contacts and uses one reference distance per element.'))
    R.append(('then repeatedly fits a random forest to the revealed barriers', 'then repeatedly fits a random forest [113] to the revealed barriers'))
    R.append(('Structure-based models and descriptors of experimental conductivity should therefore be compared against a disorder baseline.',
              'Structure-based models and descriptors of experimental conductivity [17, 116] should therefore be compared against a disorder baseline.'))
    # discussion
    R.append(('which may explain why sulfides remain the weakest chemistry for every descriptor.',
              'which may explain why sulfides remain the weakest chemistry for every descriptor; in sulfide argyrodites, lattice polarisability is known to shift the activation energy [114].'))
    R.append(('Like Δd it fails for Mg structure-level barriers (Appendix B) and is weak for sulfides;',
              'Like Δd it fails for Mg structure-level barriers (Appendix B), for which changes in coordination along the path are known to control mobility [115], and it is weak for sulfides;'))
    # declarations before Appendix A
    R.append(('<h2>Appendix A. Structure-level percolation</h2>', DECL + '<h2>Appendix A. Structure-level percolation</h2>'))
    R += DOI_ADD
    for a, b in R:
        n = h.count(a); assert n == 1, (n, a[:90]); h = h.replace(a, b)
    # screening length in the optimisation tables and text: rho followed by '=' or '∈' and a value in Å
    h, k = re.subn(r'ρ(\s*(?:=|∈)\s*(?:\{[^}]*\}|[\d.]+)\s*Å)', r'ℓ\1', h)
    assert k == 11, k
    # new reference entries (renumbered by first citation in build_paper.py)
    blk = ''.join(f'<p>[{n}] {t}</p>\n' for n, t in NEWREFS.items())
    h = h.replace('</div>\n</body></html>', blk + '</div>\n</body></html>'); assert h.count(blk) == 1
    for bad in ['10.1063/1.341650<', '10.1007/BF01342511', 'version 4.2', 'after version 3', 'λ ∈ {0 … ∞}', '/ρ)']:
        assert bad not in h, bad
    return h
