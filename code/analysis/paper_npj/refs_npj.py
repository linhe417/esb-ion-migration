"""Reference list of the npj-format manuscript (Nature style). Keys are cited in the text as [[key]] or [[key1,key2]].
The 41 references of v4.4 were checked against Crossref/arXiv on 2026-11-18; the 13 marked 'new' were checked against
Crossref on 2026-11-20 (scratchpad crossref_npj). Numbers are assigned by order of first citation in build_npj.py."""

REFS = {
    'bachman': 'Bachman, J. C. et al. Inorganic solid-state electrolytes for lithium batteries: mechanisms and properties governing ion conduction. <i>Chem. Rev.</i> <b>116</b>, 140–162 (2016).',
    'famprikis': 'Famprikis, T., Canepa, P., Dawson, J. A., Islam, M. S. &amp; Masquelier, C. Fundamentals of inorganic solid-state electrolytes for batteries. <i>Nat. Mater.</i> <b>18</b>, 1278–1291 (2019).',
    'sendek': 'Sendek, A. D. et al. Holistic computational structure screening of more than 12 000 candidates for solid lithium-ion conductor materials. <i>Energy Environ. Sci.</i> <b>10</b>, 306–320 (2017).',
    'muy': 'Muy, S. et al. High-throughput screening of solid-state Li-ion conductors using lattice-dynamics descriptors. <i>iScience</i> <b>16</b>, 270–282 (2019).',
    'zhang': 'Zhang, Y. et al. Unsupervised discovery of solid-state lithium ion conductors. <i>Nat. Commun.</i> <b>10</b>, 5260 (2019).',
    'mp': 'Jain, A. et al. Commentary: The Materials Project: a materials genome approach to accelerating materials innovation. <i>APL Mater.</i> <b>1</b>, 011002 (2013).',  # new
    'henkelman': 'Henkelman, G., Uberuaga, B. P. &amp; Jónsson, H. A climbing image nudged elastic band method for finding saddle points and minimum energy paths. <i>J. Chem. Phys.</i> <b>113</b>, 9901–9904 (2000).',
    'sheppard': 'Sheppard, D., Terrell, R. &amp; Henkelman, G. Optimization methods for finding minimum energy paths. <i>J. Chem. Phys.</i> <b>128</b>, 134106 (2008).',  # new
    'wang': 'Wang, Y. et al. Design principles for solid-state lithium superionic conductors. <i>Nat. Mater.</i> <b>14</b>, 1026–1031 (2015).',
    'he': 'He, X., Zhu, Y. &amp; Mo, Y. Origin of fast ion diffusion in super-ionic conductors. <i>Nat. Commun.</i> <b>8</b>, 15893 (2017).',
    'zeng': 'Zeng, Y. et al. High-entropy mechanism to boost ionic conductivity. <i>Science</i> <b>378</b>, 1320–1324 (2022).',
    'adams2009': 'Adams, S. &amp; Rao, R. P. Transport pathways for mobile ions in disordered solids from the analysis of energy-scaled bond-valence mismatch landscapes. <i>Phys. Chem. Chem. Phys.</i> <b>11</b>, 3210 (2009).',  # new
    'brown': 'Brown, I. D. Recent developments in the methods and applications of the bond valence model. <i>Chem. Rev.</i> <b>109</b>, 6858–6919 (2009).',  # new
    'softbv': 'Chen, H., Wong, L. L. &amp; Adams, S. SoftBV – a software tool for screening the materials genome of inorganic fast ion conductors. <i>Acta Crystallogr. B</i> <b>75</b>, 18–33 (2019).',
    'adams2011': 'Adams, S. &amp; Rao, R. P. High power lithium ion battery materials by computational design. <i>Phys. Status Solidi A</i> <b>208</b>, 1746–1753 (2011).',
    'avdeev': 'Avdeev, M., Sale, M., Adams, S. &amp; Rao, R. P. Screening of the alkali-metal ion containing materials from the Inorganic Crystal Structure Database (ICSD) for high ionic conductivity pathways using the bond valence method. <i>Solid State Ion.</i> <b>225</b>, 43–46 (2012).',
    'nakayama': 'Nakayama, M., Kimura, M., Jalem, R. &amp; Kasuga, T. Efficient automatic screening for Li ion conductive inorganic oxides with bond valence pathway models and percolation algorithm. <i>Jpn. J. Appl. Phys.</i> <b>55</b>, 01AH05 (2016).',
    'xiao': 'Xiao, R., Li, H. &amp; Chen, L. High-throughput design and optimization of fast lithium ion conductors by the combination of bond-valence method and density functional theory. <i>Sci. Rep.</i> <b>5</b>, 14227 (2015).',
    'france': 'France-Lanord, A., Asahi, R., Leblanc, B., Lee, J. &amp; Wimmer, E. Highly efficient evaluation of diffusion networks in Li ionic conductors using a 3D-corrugation descriptor. <i>Sci. Rep.</i> <b>9</b>, 15123 (2019).',
    'zimmermann': 'Zimmermann, N. E. R. et al. Electrostatic estimation of intercalant jump-diffusion barriers using finite-size ion models. <i>J. Phys. Chem. Lett.</i> <b>9</b>, 628–634 (2018).',
    'rong2016': 'Rong, Z., Kitchaev, D., Canepa, P., Huang, W. &amp; Ceder, G. An efficient algorithm for finding the minimum energy path for cation migration in ionic materials. <i>J. Chem. Phys.</i> <b>145</b>, 074112 (2016).',
    'kahle2018': 'Kahle, L., Marcolongo, A. &amp; Marzari, N. Modeling lithium-ion solid-state electrolytes with a pinball model. <i>Phys. Rev. Mater.</i> <b>2</b>, 065405 (2018).',
    'sotoudeh': 'Sotoudeh, M. &amp; Groß, A. Descriptor and scaling relations for ion mobility in crystalline solids. <i>JACS Au</i> <b>2</b>, 463–471 (2022).',
    'saravanan': 'Saravanan, R. S., Schwarz, C. E., Adams, F., Amirian, K. &amp; Mo, Y. A simple descriptor for solid-state ionic conductors across chemistries. <i>Adv. Mater.</i> e75410 (2026).',
    'uma': 'Wood, B. M. et al. UMA: a family of universal models for atoms. Preprint at https://arxiv.org/abs/2506.23971 (2025).',
    'deiseroth': 'Deiseroth, H.-J. et al. Li<sub>6</sub>PS<sub>5</sub>X: a class of crystalline Li-rich solids with an unusually high Li<sup>+</sup> mobility. <i>Angew. Chem. Int. Ed.</i> <b>47</b>, 755–758 (2008).',  # new
    'born': 'Born, M. &amp; Mayer, J. E. Zur Gittertheorie der Ionenkristalle. <i>Z. Phys.</i> <b>75</b>, 1–18 (1932).',
    'nosek': 'Nosek, B. A., Ebersole, C. R., DeHaven, A. C. &amp; Mellor, D. T. The preregistration revolution. <i>Proc. Natl Acad. Sci. USA</i> <b>115</b>, 2600–2606 (2018).',  # new
    'wolf': 'Wolf, D., Keblinski, P., Phillpot, S. R. &amp; Eggebrecht, J. Exact method for the simulation of Coulombic systems by spherically truncated, pairwise <i>r</i><sup>−1</sup> summation. <i>J. Chem. Phys.</i> <b>110</b>, 8254–8282 (1999).',
    'vanderven': 'Van der Ven, A., Ceder, G., Asta, M. &amp; Tepesch, P. D. First-principles theory of ionic diffusion with nondilute carriers. <i>Phys. Rev. B</i> <b>64</b>, 184307 (2001).',
    'litraj': 'Dembitskiy, A. D. et al. Benchmarking machine learning models for predicting lithium ion migration. <i>npj Comput. Mater.</i> <b>11</b>, 131 (2025).',
    'devi': 'Devi, R., Balasubramanian, A., Butler, K. T. &amp; Sai Gautam, G. A literature-derived dataset of migration barriers for quantifying ionic transport in battery materials. <i>Sci. Data</i> <b>12</b>, 1922 (2025).',
    'ong2011': 'Ong, S. P. et al. Voltage, stability and diffusion barrier differences between sodium-ion and lithium-ion intercalation materials. <i>Energy Environ. Sci.</i> <b>4</b>, 3680 (2011).',  # new
    'canepa': 'Canepa, P. et al. Odyssey of multivalent cathode materials: open questions and future challenges. <i>Chem. Rev.</i> <b>117</b>, 4287–4341 (2017).',  # new
    'bvlain': 'Dembitskiy, A. BVlain: bond valence site energy calculator, version 0.25.1. https://github.com/dembart/BVlain.',
    'breiman': 'Breiman, L. Random forests. <i>Mach. Learn.</i> <b>45</b>, 5–32 (2001).',
    'lookman': 'Lookman, T., Balachandran, P. V., Xue, D. &amp; Yuan, R. Active learning in materials science with emphasis on adaptive sampling using uncertainties for targeted design. <i>npj Comput. Mater.</i> <b>5</b>, 21 (2019).',
    'alpen': 'Alpen, U. v., Rabenau, A. &amp; Talat, G. H. Ionic conductivity in Li<sub>3</sub>N single crystals. <i>Appl. Phys. Lett.</i> <b>30</b>, 621–623 (1977).',  # new
    'murugan': 'Murugan, R., Thangadurai, V. &amp; Weppner, W. Fast lithium ion conduction in garnet-type Li<sub>7</sub>La<sub>3</sub>Zr<sub>2</sub>O<sub>12</sub>. <i>Angew. Chem. Int. Ed.</i> <b>46</b>, 7778–7781 (2007).',  # new
    'usmnet': 'Liu, Y. et al. Automatic generation of inorganic solid-state electrolytes via unified multi-modal network. <i>Small</i> e75978 (2026).',
    'obelix': 'Therrien, F. et al. OBELiX: a curated dataset of crystal structures and experimentally measured ionic conductivities for lithium solid-state electrolytes. <i>Digit. Discov.</i> <b>5</b>, 910–918 (2026).',
    'hargreaves': 'Hargreaves, C. J. et al. A database of experimentally measured lithium solid electrolyte conductivities evaluated with machine learning. <i>npj Comput. Mater.</i> <b>9</b>, 9 (2023).',
    'kahle2020': 'Kahle, L., Marcolongo, A. &amp; Marzari, N. High-throughput computational screening for solid-state Li-ion conductors. <i>Energy Environ. Sci.</i> <b>13</b>, 928–948 (2020).',
    'kraft': 'Kraft, M. A. et al. Influence of lattice polarizability on the ionic conductivity in the lithium superionic argyrodites Li<sub>6</sub>PS<sub>5</sub>X (X = Cl, Br, I). <i>J. Am. Chem. Soc.</i> <b>139</b>, 10909–10918 (2017).',
    'jun': 'Jun, K. et al. Lithium superionic conductors with corner-sharing frameworks. <i>Nat. Mater.</i> <b>21</b>, 924–931 (2022).',
    'rong2015': 'Rong, Z. et al. Materials design rules for multivalent ion mobility in intercalation structures. <i>Chem. Mater.</i> <b>27</b>, 6016–6021 (2015).',
    'dyre': 'Dyre, J. C. The random free-energy barrier model for ac conduction in disordered solids. <i>J. Appl. Phys.</i> <b>64</b>, 2456–2468 (1988).',
    'm3gnet': 'Chen, C. &amp; Ong, S. P. A universal graph deep learning interatomic potential for the periodic table. <i>Nat. Comput. Sci.</i> <b>2</b>, 718–728 (2022).',  # new
    'pymatgen': 'Ong, S. P. et al. Python Materials Genomics (pymatgen): a robust, open-source python library for materials analysis. <i>Comput. Mater. Sci.</i> <b>68</b>, 314–319 (2013).',
    'shannon': 'Shannon, R. D. Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides. <i>Acta Crystallogr. A</i> <b>32</b>, 751–767 (1976).',
    'spglib': 'Togo, A., Shinohara, K. &amp; Tanaka, I. Spglib: a software library for crystal symmetry search. <i>Sci. Technol. Adv. Mater. Methods</i> <b>4</b>, 2384822 (2024).',
    'ase': 'Hjorth Larsen, A. et al. The atomic simulation environment—a Python library for working with atoms. <i>J. Phys. Condens. Matter</i> <b>29</b>, 273002 (2017).',  # new
    'wilson': 'Wilson, E. B. Probable inference, the law of succession, and statistical inference. <i>J. Am. Stat. Assoc.</i> <b>22</b>, 209–212 (1927).',
    'davison': 'Davison, A. C. &amp; Hinkley, D. V. <i>Bootstrap Methods and their Application</i> (Cambridge Univ. Press, 1997).',  # new
}
NEW = {'mp', 'sheppard', 'adams2009', 'brown', 'deiseroth', 'nosek', 'ong2011', 'canepa', 'alpen', 'murugan', 'm3gnet', 'ase', 'davison'}
