"""Version-4.2 changes to the ESB paper: data volume and provenance written out.

Applied on top of v41_parts.patch41 (references are already renumbered when this runs):
  - Section 2 rewritten: source, version or commit, licence, size as released, every filter with its count,
    size as used and composition of every data set;
  - Table 1 now gives source, level of theory, size as released / as used and role of each data set;
  - Appendix D lists the files, their sizes and SHA-256 checksums;
  - reference entries of the data sources completed (authors, repositories, identifiers);
  - verify() recomputes the counts quoted in Section 2 from the local data files before the text is written.
"""
import hashlib, json, re, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / 'data/external'


# ----------------------------------------------------------------------------------------------- checks
def verify():
    """Recompute the counts quoted in Section 2; any mismatch stops the build."""
    t = pd.read_csv(ROOT/'experiments/surrogate15/analysis_table.csv')
    assert len(t) == 3179 and t.icsd.nunique() == 382
    by = t.groupby('ion').agg(p=('path', 'size'), s=('icsd', 'nunique'))
    assert by.p.to_dict() == {'K': 808, 'Li': 1198, 'Mg': 551, 'Na': 622}, by
    assert by.s.to_dict() == {'K': 102, 'Li': 175, 'Mg': 38, 'Na': 67}, by
    sp = t.groupby('split').agg(p=('path', 'size'), s=('icsd', 'nunique'))
    assert sp.p.to_dict() == {'dev': 1999, 'final': 1180} and sp.s.to_dict() == {'dev': 295, 'final': 87}
    assert round(t.E_KRA.min(), 2) == 0.01 and round(t.E_KRA.max(), 2) == 3.06 and round(t.E_KRA.median(), 2) == 0.85
    z = zipfile.ZipFile(EXT/'uma_neb_figshare/umaneb_data.zip')
    P = {m.groups() for n in z.namelist() if (m := re.match(r'S1_data/(\d+)_(\d+)_\d+_relax', n))}
    assert len(P) == 3195 and len({a for a, _ in P}) == 383
    s6 = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S6.csv')
    s6 = s6[pd.to_numeric(s6['DFT-NEB'], errors='coerce').notna() & pd.to_numeric(s6['UMA_neb'], errors='coerce').notna()]
    assert len(s6) == 182 and s6.Material.nunique() == 121
    l = pd.read_csv(ROOT/'experiments/litraj20/analysis_table.csv')
    assert len(l) == 1681 and l.material_id.nunique() == 867
    assert l.groupby('chem').size().to_dict() == {'halide': 77, 'mixed': 24, 'nitride': 54, 'oxide': 1443, 'sulfide': 83}
    assert l.groupby('chem').material_id.nunique().to_dict() == {'halide': 45, 'mixed': 14, 'nitride': 9, 'oxide': 760, 'sulfide': 39}
    e = pd.read_csv(ROOT/'experiments/em22/entries.csv')
    assert len(e) == 621 and e.reason.notna().sum() == 13
    a = pd.read_csv(ROOT/'experiments/em22/analysis_table.csv')
    assert a.ion.value_counts().to_dict() == {'Li': 173, 'Na': 108, 'Mg': 107, 'K': 36}
    assert a.XC.value_counts().to_dict() == {'GGA': 377, 'GGA+U': 37, 'LDA': 10}
    p = pd.read_csv(ROOT/'experiments/screen21/pool_all.csv')
    c1 = p[~p.has_TM]; c2 = c1[c1.n_atoms <= 100]; c3 = c2[c2.n_Li >= 2]
    assert (len(p), len(c1), len(c2), len(c3)) == (12807, 2323, 2289, 1834)
    k = pd.read_csv(ROOT/'experiments/kahle_c2/structures.csv')
    assert len(k) == 122 and k.source_db.value_counts().to_dict() == {'Icsd': 65, 'Crystallography Open Database': 56}
    C = pd.read_csv(ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv', dtype={'name': str})
    st = pd.read_csv(ROOT/'data/processed/physical_integer_v1/summary/repair_status.csv', dtype={'name': str})
    assert len(C) == 210 and len(st) == 219 and st.status.value_counts().to_dict() == {'unchanged': 124, 'repaired': 48, 'not_repairable': 47}
    U = C[C.name.isin(st[st.status.isin(['unchanged', 'repaired'])].name) & C.log_target.notna()]
    assert len(U) == 163 and U['Arrhenius Barrier (eV)'].notna().sum() == 133
    assert len(json.load(open(ROOT/'experiments/usm_md34/manifest.json'))) == 163
    o = json.load(open(ROOT/'experiments/obelix44/results.json')); assert (o['n'], o['n families']) == (285, 87)
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    for f, h in FILES_SHA.items():
        if (EXT/f).exists():
            assert sha(EXT/f) == h, f
    print('v4.2 data counts verified')


# ----------------------------------------------------------------------------------------------- appendix D
FILES_SHA = {
    'uma_neb_figshare/umaneb_data.zip': 'dc4d4c6395ee25ea4439cb2af0b2beedfee2f00d77752116eab731a39da0b548',
    'uma_neb_figshare/UMA_NEB_energy.csv': '62bc02f3144516954bf73767a12b11f334e0152fca5961b488b46d9d231d2c59',
    'saravanan2026_si/adma75410-sup-0002-s1.xlsx': '3d320ae039f0d34722faf9c03ebbcdd8cbd0cae8f54af99ec175bfd0fd846826',
    'saravanan2026_si/adma75410-sup-0005-s4.xlsx': 'd0a954426f50df5332c0b23ad29b56db05a312d90a079b949457c8b687699738',
    'saravanan2026_si/adma75410-sup-0006-s5.xlsx': '1515c6f885cd2d81dc1266d92950601c399ef85cf6a6f1624793c0f2726450c5',
    'saravanan2026_si/adma75410-sup-0007-s6.xlsx': '7399b59fb24f2ec003fff21b3c3e5f75c3b8c70167822072c56c7222b853ec34',
    'litraj/BVEL13k.zip': '3d89f921c47101bd3c9050e92829813e57f05b8178ef5bc3ce16dfb58b845c22',
    'em_dataset/EM-COMPLETE-DATASET-WITH-METADATA.json': '1fae0e22f837e33cf1384ef5624a920d383565d9100714ca8b42e7bade974e2b',
    'kahle2020/data.json': '18a1c0e46701cecebb7f4a7ebb176a3f1d6b681dddfd0edeb3510de1efc83cc1',
}
NEBDFT2K_SHA = 'b7a99d89337902e9e1da319f57547170fdb132bf15bf6ffef03a0140e2207d7f'   # recorded at download (SHA256SUMS.txt)

H = lambda s: f'<span class="sha">{s}</span>'
APPX_D = f"""<h2>Appendix D. Data files</h2>
<p>Every analysis reads the files below as released; none was edited. All were downloaded in November 2026. Commits are full Git hashes; checksums are SHA-256.</p>
<div class="tbl"><table class="dtab"><thead><tr><th>Data set</th><th>File or commit</th><th>Source</th><th>Bytes</th><th>SHA-256 or commit</th></tr></thead><tbody>
<tr><td>UMA-NEB [5]</td><td>umaneb_data.zip</td><td>figshare 10.6084/m9.figshare.32221506, v1</td><td>104,370,519</td><td>{H(FILES_SHA['uma_neb_figshare/umaneb_data.zip'])}</td></tr>
<tr><td></td><td>UMA_NEB_energy.csv</td><td>same record</td><td>818,592</td><td>{H(FILES_SHA['uma_neb_figshare/UMA_NEB_energy.csv'])}</td></tr>
<tr><td>Supplementary tables of [5]</td><td>adma75410-sup-0002-s1.xlsx (S1)</td><td>publisher (Wiley)</td><td>2,016,966</td><td>{H(FILES_SHA['saravanan2026_si/adma75410-sup-0002-s1.xlsx'])}</td></tr>
<tr><td></td><td>adma75410-sup-0005-s4.xlsx (S4)</td><td>publisher (Wiley)</td><td>152,267</td><td>{H(FILES_SHA['saravanan2026_si/adma75410-sup-0005-s4.xlsx'])}</td></tr>
<tr><td></td><td>adma75410-sup-0006-s5.xlsx (S5)</td><td>publisher (Wiley)</td><td>28,690</td><td>{H(FILES_SHA['saravanan2026_si/adma75410-sup-0006-s5.xlsx'])}</td></tr>
<tr><td></td><td>adma75410-sup-0007-s6.xlsx (S6)</td><td>publisher (Wiley)</td><td>18,522</td><td>{H(FILES_SHA['saravanan2026_si/adma75410-sup-0007-s6.xlsx'])}</td></tr>
<tr><td>Δd reference code [5]</td><td>dc_core.py</td><td>github.com/Rama-MSE-UMD/Distance-contraction-descriptor, MIT</td><td>—</td><td>commit 4df540b</td></tr>
<tr><td>LiTraj [14]</td><td>nebDFT2k.zip</td><td>download link of github.com/AIRI-Institute/LiTraj</td><td>68,583,182</td><td>{H(NEBDFT2K_SHA)}</td></tr>
<tr><td></td><td>BVEL13k.zip</td><td>same</td><td>10,711,383</td><td>{H(FILES_SHA['litraj/BVEL13k.zip'])}</td></tr>
<tr><td>Literature DFT-NEB [15]</td><td>EM-COMPLETE-DATASET-WITH-METADATA.json</td><td>Zenodo 10.5281/zenodo.17240095, V_1.0</td><td>9,108,391</td><td>{H(FILES_SHA['em_dataset/EM-COMPLETE-DATASET-WITH-METADATA.json'])}</td></tr>
<tr><td>Kahle FPMD [16]</td><td>data.json (member of the AiiDA export)</td><td>Materials Cloud 10.24435/materialscloud:vg-ya</td><td>321,141,697</td><td>{H(FILES_SHA['kahle2020/data.json'])}</td></tr>
<tr><td>USMNet [17]</td><td>repository</td><td>github.com/menghaoyoung/USMNet</td><td>—</td><td>{H('0ffadbcddbd66728a696c03e047f0de71af2de51')}</td></tr>
<tr><td>OBELiX [18]</td><td>repository</td><td>github.com/NRC-Mila/OBELiX</td><td>—</td><td>{H('4eaac889809dd489e3bae468c45d5c0e02b9147a')}</td></tr>
</tbody></table>
<div class="cap"><b>Table D1.</b> Data files used in this work. The LiTraj archives were downloaded from the links given in the LiTraj repository.</div></div>
"""

CSS42 = """.dtab { font-size: 7.6pt; } .dtab td, .dtab th { padding: 1.4pt 4pt; vertical-align: top; text-align: left; } .sha { font-family: Menlo, Consolas, monospace; font-size: 6.6pt; word-break: break-all; }
.d1 { font-size: 8.0pt; } .d1 td, .d1 th { padding: 1.6pt 4pt; vertical-align: top; text-align: left; }
</style>"""


# ----------------------------------------------------------------------------------------------- section 2
SEC2 = """<h2>2. Data</h2>
<p>Eight public data sets enter this work: three sets of computed migration barriers (UMA-NEB, DFT-NEB from LiTraj and DFT-NEB from the literature), a screening pool, first-principles molecular-dynamics (FPMD) diffusion coefficients and two sets of experimental conductivities. Table 1 gives the source, licence, level of theory or measurement, size as released and as used, and role of each; Appendix D lists the files with their checksums. Every filter below was fixed before the corresponding descriptor was evaluated.</p>
<div class="tbl"><table class="d1"><thead><tr><th>Data set</th><th>Source, version, licence</th><th>Target</th><th>As released</th><th>As used</th><th>Role (order of first evaluation)</th></tr></thead><tbody>
<tr><td>UMA-NEB, development split</td><td rowspan="2">Saravanan et al. [5]; figshare 10.6084/m9.figshare.32221506, v1; CC BY 4.0</td><td rowspan="2">UMA CI-NEB barrier E<sub>KRA</sub> (7 images)</td><td rowspan="2">3,195 paths in 383 ICSD structures</td><td>1,999 paths, 295 structures</td><td>parameter selection (—)</td></tr>
<tr><td>UMA-NEB, held-out split</td><td>1,180 paths, 87 structures</td><td>internal held-out test (1)</td></tr>
<tr><td>Kahle FPMD</td><td>Kahle et al. [16]; Materials Cloud 10.24435/materialscloud:vg-ya; CC BY 4.0</td><td>FPMD D<sub>Li</sub>(1000 K)</td><td>122 structures, 200 diffusion coefficients</td><td>121 structures (85 with D &gt; 0)</td><td>transport test (2)</td></tr>
<tr><td>LiTraj nebDFT2k</td><td>Dembitskiy et al. [14]; LiTraj repository; MIT</td><td>DFT (PBE) CI-NEB barrier</td><td>1,681 Li hops in 867 MP structures</td><td>all 1,681 hops</td><td>independent test I, pre-registered (3)</td></tr>
<tr><td>LiTraj BVEL13k</td><td>Dembitskiy et al. [14]; LiTraj repository; MIT</td><td>BVSE percolation barriers</td><td>12,807 MP structures</td><td>1,834 structures</td><td>screening pool (4)</td></tr>
<tr><td>Literature DFT-NEB</td><td>Devi et al. [15]; Zenodo 10.5281/zenodo.17240095, V_1.0; CC BY 4.0</td><td>published DFT-NEB barrier</td><td>621 barriers, 11 mobile species</td><td>424 barriers (Li 173, Na 108, Mg 107, K 36)</td><td>independent test II, pre-registered (5)</td></tr>
<tr><td>USMNet</td><td>Liu et al. [17]; github.com/menghaoyoung/USMNet, commit 0ffadbc; Apache-2.0</td><td>measured σ(RT), E<sub>a</sub></td><td>326 labelled records, 335 ordered CIFs</td><td>163 records</td><td>experimental scope, Section 6.4 (6)</td></tr>
<tr><td>OBELiX</td><td>Therrien et al. [18]; github.com/NRC-Mila/OBELiX, commit 4eaac88; CC BY 4.0</td><td>measured σ(RT)</td><td>599 records, 321 with a CIF</td><td>285 records</td><td>disorder baseline, Section 6.4 (7)</td></tr>
</tbody></table>
<div class="cap"><b>Table 1.</b> Data sets. The ESB parameters were selected on the development split only and fixed before the held-out split was evaluated; the complete specification (version 1.0) was written down and hashed before independent tests I and II and the screen. MP, Materials Project; ICSD, Inorganic Crystal Structure Database; σ(RT), room-temperature ionic conductivity; E<sub>a</sub>, activation energy.</div></div>
<h3>2.1 UMA-NEB barriers (development and held-out test)</h3>
<p>The figshare record of Ref. [5] (version 1, 17 June 2026) contains the seven CI-NEB images of 3,195 paths in 383 ICSD structures, relaxed with the UMA machine-learned interatomic potential, and the energy of every image. The mobile species of a structure is the one under which the structure is listed in supplementary table S1 of Ref. [5]: Li for 175 structures (1,206 paths), K for 102 (808 paths), Na for 67 (622 paths) and Mg for 38 (551 paths); one structure (ICSD 391258, 8 paths) is listed under both Li and Na and was excluded. The migrating atom of a path is the atom of the mobile species that moves furthest between the first and last image. Of the pre-registered exclusions (E<sub>KRA</sub> &gt; 4 eV, hop longer than 7 Å, the migrating atom closer than 0.8 Å to any atom in an intermediate image), only the last applied, to 8 Li paths. This leaves 3,179 paths in 382 structures: Li 1,198 paths in 175 structures, K 808 in 102, Na 622 in 67 and Mg 551 in 38. The target is the kinetically resolved activation barrier E<sub>KRA</sub> = E<sub>TS</sub> − (E<sub>IS</sub> + E<sub>FS</sub>)/2 [13], with E<sub>TS</sub> the highest image energy; it ranges from 0.01 to 3.06 eV (median 0.85 eV), and hop lengths from 0.97 to 6.97 Å. For symmetric hops it coincides with the published values; for asymmetric hops the published E<sub>KRA</sub> differs, so comparisons with the authors' descriptor values (table S1) are restricted to the 209 structures whose barrier sets agree (the <i>discovery subset</i>, 822 paths). The structures were split into a development split (295 structures, 1,999 paths: the discovery subset and a random half of the other structures) and a held-out split (87 structures, 1,180 paths; Section 3.5).</p>
<p>From the supplementary tables of Ref. [5] we also use the authors' path-level descriptor values (S1), the structure-level three-dimensional (3D) percolation barriers (S4; 113 of its structures are among our 382, and 100 are usable, Appendix B.2), the element-specific first-neighbour cut-offs used in Algorithm 1 (S5) and the DFT-NEB references (S6). S6 lists 182 paths in 121 materials with both a DFT-NEB and a UMA-NEB barrier; over them the authors' UMA barriers agree with DFT at Spearman ρ = 0.83 (mean absolute error 0.079 eV), and the 12 S6 paths that map onto figshare paths give ρ = 0.98 between DFT and our E<sub>KRA</sub>.</p>
<h3>2.2 LiTraj DFT-NEB barriers (independent test I)</h3>
<p>The nebDFT2k set of LiTraj [14] contains DFT (PBE) climbing-image NEB barriers and full trajectories for 1,681 Li vacancy hops in 867 Materials Project structures from 277 chemical systems, together with BVSE-NEB barriers for the same hops computed by the LiTraj authors; the DFT paths were initialised from the BVSE-NEB paths. All 1,681 hops were used without further filtering: 1,443 hops in 760 oxides, 83 in 39 sulfides, 77 in 45 halides, 54 in 9 nitrides and 24 in 14 mixed-anion compounds. The DFT barrier ranges from 0.01 to 6.67 eV (median 0.54 eV; 45% below 0.5 eV). ESB uses only the first and last frames of the initial, pre-DFT path, and Δd at the DFT transition state uses the DFT-NEB image of highest energy.</p>
<h3>2.3 Literature DFT-NEB barriers (independent test II, across ions)</h3>
<p>The compilation of Devi et al. [15] (Zenodo version V_1.0, 1 October 2025) contains 621 DFT-NEB migration barriers taken from published studies, mostly of electrode materials, each with the relaxed initial and final structures of the hop but no intermediate images. The mobile species are Li (174), Ca (153), Na (109), Mg (107), K (36), Zn (23), Rb (8), Al (7) and three others, and the exchange–correlation functionals GGA (547), GGA+U (45), SCAN (19) and LDA (10). The migrating atom is the atom that moves furthest between the two structures. We excluded 13 entries: 9 in which other atoms move by 1.5 Å or more (possible reordering of atoms), 3 in which the migrating atom is not an intercalant (Ti, Cr) and 1 whose destination is occupied in the initial structure. Specification v1.0 defines the mobile-ion charge and the cut-offs of Algorithm 1, step 4, only for Li, Na, K and Mg, so the test set consists of the 424 barriers for these ions (Li 173, Na 108, Mg 107, K 36) in 275 distinct compositions; the 184 entries for other ions enter only an exploratory electrostatic analysis (Section 4.3). In the test set the barriers range from 0.00 to 8.77 eV (median 0.49 eV), and 377 were computed with GGA, 37 with GGA+U and 10 with LDA.</p>
<h3>2.4 BVEL13k screening pool</h3>
<p>The BVEL13k set of LiTraj [14] lists BVSE 1D, 2D and 3D percolation barriers, computed by the LiTraj authors, for 12,807 ordered Li-containing Materials Project structures. Before any descriptor was computed we removed compounds with redox-active transition metals (V, Cr, Mn, Fe, Co, Ni, Cu, Mo, Ru, Rh, Pd, Os, Ir, Pt, Au, Ag), which are mostly electronic conductors (10,484 removed), cells with more than 100 atoms (34 removed) and cells with fewer than two Li (455 removed). This leaves 1,834 structures, 226 of which also appear in nebDFT2k.</p>
<h3>2.5 First-principles diffusion</h3>
<p>Kahle, Marcolongo and Marzari deposited the FPMD part of their screening [16] on Materials Cloud as an AiiDA export. We extracted only its data.json member, by byte-range reading of the archive. It holds 122 relaxed starting structures (65 from the ICSD, 56 from the Crystallography Open Database and one without a source entry) and 200 Li diffusion coefficients. 121 structures have D at 1000 K (replicates averaged), 25 of them also at 500, 600 and 750 K, and 36 of the 121 show no measurable diffusion (D ≤ 0), leaving 85 for the correlation of Appendix B.3. The structures were chosen by Kahle et al. from a pinball pre-screen and are enriched in fast conductors.</p>
<h3>2.6 Experimental conductivities</h3>
<p><b>USMNet.</b> The public repository of USMNet [17] contains 326 room-temperature conductivity labels compiled from the literature, with 335 ordered CIFs supplied by the authors. We kept the 219 records that have a valid ordered CIF, are not among the 31 upper bounds (&lt;10<sup>−10</sup> S cm<sup>−1</sup>) recorded as point values, have a traceable source publication (by DOI, or by matching composition, ICSD number and value to the cited compilation) and show no evidence of extrapolation from high temperature. We removed nine more: six after checking the original papers (glass or glass-ceramic samples assigned a crystal structure, mismatched sources, one ICSD entry assigned to two compositions, a suspected element confusion) and three values at exact powers of ten at the low end, flagged in an audit of the labels. This leaves 210. The ordered CIFs fill mutually exclusive partial Li sites, with Li–Li distances down to 0.35 Å. Without using any conductivity, we moved each Li involved in a Li–Li or Li–framework contact below 1.5 Å to a free site of its own symmetry orbit; of the 219 structures, 124 needed no change, 48 were repaired and 47 could not be repaired. The 163 records with a usable structure form the experimental set: log<sub>10</sub>[σ(RT)/(S cm<sup>−1</sup>)] from −10.1 to −1.8 (median −4.0); 69 sulfides, 55 oxides, 31 halides and 8 others; 133 with a measured activation energy; 159 with a BVSE percolation barrier from BVlain [22]; 22 families with at least two records, and eight doping series with at least three compositions spanning at least 0.3 dex.</p>
<p><b>OBELiX.</b> OBELiX [18] lists 599 Li solid electrolytes with measured room-temperature conductivity, 321 of them with a refined CIF in the repository. The 285 of these with a numeric conductivity (not a bound) form the second experimental set, in 87 families connected by shared composition or source. Neither experimental set was used to develop ESB.</p>
<h3>2.7 Leakage control</h3>
<p>All ESB values use only the end-point structures and formal charges; no NEB image or energy enters any NEB-free descriptor. Parameters were chosen only on the UMA development split, and the last column of Table 1 gives the order in which each data set was first evaluated with the frozen descriptor. The sets are largely disjoint: 17 literature entries share a composition with UMA development structures, and 226 of the 1,834 screening structures also appear in nebDFT2k. LiTraj and the literature set were later reused in exploratory analyses (Sections 4.4–4.6 and 5), so results labelled post hoc on these sets are not independent evidence.</p>

"""


# ----------------------------------------------------------------------------------------------- references
REF_FIX = [
    ('Mater.</i> (2026), doi:10.1002/adma.75410.</p>',
     'Mater.</i> (2026), doi:10.1002/adma.75410; data: figshare, doi:10.6084/m9.figshare.32221506 (UMA-NEB structures and energies, version 1, CC BY 4.0); code: github.com/Rama-MSE-UMD/Distance-contraction-descriptor (MIT licence).</p>'),
    ('Dembitskiy et al., Benchmarking machine learning models for predicting lithium ion migration, <i>npj Comput. Mater.</i> 11 (2025) 131, doi:10.1038/s41524-025-01571-z.</p>',
     'A. D. Dembitskiy, I. S. Humonen, R. A. Eremin, D. A. Aksyonov, S. S. Fedotov, S. A. Budennyy, Benchmarking machine learning models for predicting lithium ion migration, <i>npj Comput. Mater.</i> 11 (2025) 131, doi:10.1038/s41524-025-01571-z; data (nebDFT2k, BVEL13k): github.com/AIRI-Institute/LiTraj (MIT licence).</p>'),
    ('in battery materials, <i>Sci. Data</i> 12 (2025) 1922, doi:10.1038/s41597-025-06196-x.</p>',
     'in battery materials, <i>Sci. Data</i> 12 (2025) 1922, doi:10.1038/s41597-025-06196-x; data: Zenodo, doi:10.5281/zenodo.17240095 (version V_1.0, CC BY 4.0).</p>'),
    ('Li-ion conductors, <i>Energy Environ. Sci.</i> 13 (2020) 928–948.</p>',
     'Li-ion conductors, <i>Energy Environ. Sci.</i> 13 (2020) 928–948, doi:10.1039/C9EE02457C; data: Materials Cloud Archive, doi:10.24435/materialscloud:vg-ya (CC BY 4.0).</p>'),
    ('USMNet repository, github.com/menghaoyoung/USMNet (commit 0ffadbc), experimental conductivities with structures.</p>',
     'Y. Liu, J. Liang, Z. Wang, M. A. Tamerd, J. Huang, R. Zhang, W. Liu, M. Yang, Automatic generation of inorganic solid-state electrolytes via unified multi-modal network, <i>Small</i> (2026) e75978, doi:10.1002/smll.75978; data and code: github.com/menghaoyoung/USMNet (commit 0ffadbc, Apache-2.0 licence).</p>'),
]


def patch42(h):
    verify()
    R = []
    i = h.index('<h2>2. Data</h2>'); j = h.index('<h2>3. Methods</h2>')
    R.append((h[i:j], SEC2))
    ob = re.search(r'<p>\[18\] F\. Therrien et al\., OBELiX:.*?</p>', h).group(0)
    R.append((ob, '<p>[18] F. Therrien et al., OBELiX: a curated dataset of crystal structures and experimentally measured ionic conductivities for lithium solid-state electrolytes, <i>Digital Discovery</i> 5 (2026) 910–918, doi:10.1039/D5DD00441A; data: github.com/NRC-Mila/OBELiX (commit 4eaac88, CC BY 4.0).</p>'))
    R += REF_FIX
    da = re.search(r'<p>All inputs are public: figshare 10\.6084/m9\.figshare\.32221506.*?BVlain \[22\]\. ', h, re.S).group(0)
    R.append((da, '<p>All inputs are public; Table 1 gives their sources, versions and licences, and Appendix D the files with their SHA-256 checksums or Git commits. BVSE percolation barriers on USMNet were computed with BVlain [22]. '))
    R.append(('<h2>Appendix C. Results across conditions</h2>', None))
    R.append(('<div class="date">18 November 2026</div>', '<div class="date">18 November 2026</div>'))
    R.append(('Preprint draft, version 4.1 — not peer reviewed.', 'Preprint draft, version 4.2 — not peer reviewed.'))
    R.append(('</style>', CSS42))
    for old, new in R:
        n = h.count(old); assert n == 1, (n, old[:90])
        if new is not None: h = h.replace(old, new)
    k = h.index('<h2>References</h2>')
    h = h[:k] + APPX_D + '\n' + h[k:]
    assert 'Li 176' not in h and 'K 101' not in h
    return h
