"""Build the JCTC Supporting Information, part 1 (Notes S1-S13), from the npj supplementary HTML.

Only presentation changes: S-numbering, references to main-text figures and sections of the JCTC manuscript, and a
reference list of its own (the npj numbers referred to the npj main text). Content and numbers are unchanged.
  python3 paper/jctc/build_si.py   ->  paper/jctc/si_part1.html
Figures were extracted from paper/npj/supplementary.pdf (pdfimages -png) into paper/jctc/si_figs/figS1-6.png.
"""
import html, re
from pathlib import Path

HERE = Path(__file__).resolve().parent; NPJ = HERE.parent/'npj'
src = (NPJ/'supplementary.html').read_text(encoding='utf-8')
man = (NPJ/'manuscript.html').read_text(encoding='utf-8')

# npj reference list (number -> formatted text)
block = man[man.index('<div class="refs">'):]; block = block[:block.index('</div>')]
NPJREF = {int(n): t for n, t in re.findall(r'<p>(\d+)\. (.*?)</p>', block)}
NPJREF[25] = ('Wood, B. M. et al. UMA: a family of universal models for atoms. In <i>Advances in Neural Information '
              'Processing Systems 38 (NeurIPS 2025)</i>, 143528–143564 (2025); arXiv:2506.23971.')

s = src
s = s.replace('<title>ESB npj Supplementary Information</title>', '<title>ESB JCTC Supporting Information</title>')
s = re.sub(r'<h1>Supplementary Information</h1>.*?</div><div class="affil">.*?</div>',
           '<h1>Supporting Information</h1><div class="authors">An Electrostatic–Steric Barrier for Ranking Ion-Migration Paths '
           'in Inorganic Solids without Nudged Elastic Band Calculations</div><div class="affil">Linhe Zheng and Jodie Yuwono*, '
           'UNSW Sydney, Sydney, NSW 2052, Australia. E-mail: z5619405@ad.unsw.edu.au (L.Z.); *j.yuwono@unsw.edu.au (J.Y., corresponding author)</div>'
           '<p>Notes S1–S13 report analyses whose methods are given in the main text (sections Theory and Computational '
           'Details); Sections S14–S17 follow after the references of this part. Equations, figures and tables without an '
           '“S” refer to the main text. References are listed at the end of this part.</p>', s, count=1, flags=re.S)

# main-text cross references (npj -> JCTC)
s = re.sub(r'Fig\.\s*3c,d \(main text\)', 'Figure 4c,d of the main text', s)
s = re.sub(r'Fig\.\s*1e,f \(main text\)', 'Figure S8e,f', s)
s = s.replace('§3.2', 'main text')
for k in ('B.6', 'B.2', 'B.3'): s = s.replace(f'see {k}', 'as in Note S11')
# American spelling in prose (file names such as neighbour23.py are kept)
for a, b in [('neighbour', 'neighbor'), ('favour', 'favor'), ('behaviour', 'behavior'), ('colour', 'color'), ('centre', 'center'),
             ('analysed', 'analyzed'), ('analysing', 'analyzing'), ('normalis', 'normaliz'), ('summaris', 'summariz'), ('minimis', 'minimiz'),
             ('maximis', 'maximiz'), ('organis', 'organiz'), ('recognis', 'recogniz'), ('labelled', 'labeled'), ('modelling', 'modeling'),
             ('parametris', 'parametriz'), ('characteris', 'characteriz'), ('randomis', 'randomiz'), ('generalis', 'generaliz'), ('licence', 'license'), ('optimised', 'optimized'), ('optimise', 'optimize')]:
    s = re.sub(a + r'(?![0-9_.])', b, s)
    s = re.sub(a.capitalize() + r'(?![0-9_.])', b.capitalize(), s)
s = s.replace('They are collected here so that Methods can follow the analyses that succeeded; each is summarised at the start of Methods.',
              'They are collected here; each is listed in Table S33.')
s = s.replace('the ESB specification (Methods)', 'the ESB specification v1.0 (main text)')
s = s.replace('ESB specification (Methods)', 'ESB specification v1.0 (main text)')
s = s.replace('form of E<sub>st</sub> of Methods', 'form of E<sub>st</sub> in the main text')
s = s.replace('used throughout Methods', 'used throughout the main text')
s = s.replace('(Methods)', '(main text)')
s = re.sub(r'(?<![A-Za-z])Methods(?![A-Za-z])', 'main text', s)
s = s.replace('optimisation', 'optimization').replace('Optimisation', 'Optimization').replace('summarised', 'summarized')

s = s.replace('the ion is far from that site; moreover E', 'the ion is far from that site, and E')
# version label 'v1.0' -> 'frozen' wording (same rules as applied to the LaTeX sources)
RULES = [
 (r'ESB Specification v1\.0', 'Frozen ESB Specification'),
 (r'the ESB specification v1\.0', 'the frozen ESB specification'),
 (r'The ESB specification v1\.0', 'The frozen ESB specification'),
 (r'ESB specification v1\.0', 'frozen ESB specification'),
 (r'the specification v1\.0 was', 'the specification was'),
 (r'Specification v1\.0 defines', 'The frozen specification defines'),
 (r'specification v1\.0', 'specification'),
 (r'the frozen v1\.0', 'the frozen specification'),
 (r'with the v1\.0 grid', 'with the final grid'),
 (r'use the v1\.0 grid', 'use the final grid'),
 (r'In the v1\.0 setting', 'In the frozen setting'),
 (r'better than v1\.0', 'better than the frozen setting'),
 (r'beat v1\.0', 'beat the frozen setting'),
 (r'over v1\.0', 'over the frozen setting'),
 (r'the dashed line marks v1\.0', 'the dashed line marks the frozen value'),
 (r'implementation of ESB v1\.0', 'implementation of ESB'),
 (r'Full ESB \(v1\.0\)', 'Full ESB (frozen)'),
 (r'v1\.0 \(frozen\)', 'Frozen'),
 (r'\(v1\.0\)', '(frozen)'),
 (r'v1\.0 on the same folds', 'Frozen on the same folds'),
 (r'ESB v1\.0', 'ESB'),
]
def apply(s):
    for a, b in RULES: s = re.sub(a, b, s)
    return s
s = apply(s)
# S-numbering
s = re.sub(r'Supplementary Notes (\d+)[–-](\d+)', r'Notes S\1–S\2', s)
s = re.sub(r'Supplementary Notes (\d+), (\d+)', r'Notes S\1, S\2', s)
s = re.sub(r'Supplementary Note (\d+)', r'Note S\1', s)
s = re.sub(r'Supplementary Tables ([0-9][0-9,–\- and]*[0-9])', lambda m: 'Tables ' + re.sub(r'(\d+)', r'S\1', m.group(1)), s)
s = re.sub(r'Supplementary Table (\d+)', r'Table S\1', s)
s = re.sub(r'Supplementary Figs?\. (\d+)', r'Figure S\1', s)
for i, name in enumerate(['fig1_auc', 'fig3_screening', 'fig_independent', 'fig_ladder', 'fig2_structure', 'fig_kahle'], 1):
    s = s.replace(f'src="../paper_c2/{name}.png"', f'src="si_figs/figS{i}.png"')
assert not re.search(r'Supplementary (Note|Table|Fig)', s), re.findall(r'.{0,60}Supplementary.{0,60}', s, flags=re.S)[:5]

# citations: ' <sup>n,m–k</sup>' -> own numbering in order of first appearance
order = []
def expand(x):
    out = []
    for part in x.split(','):
        a, _, b = part.replace('–', '-').partition('-')
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out
def renum(m):
    nums = []
    for n in expand(m.group(1)):
        if n not in order: order.append(n)
        nums.append(order.index(n) + 1)
    return f' <sup>{",".join(map(str, sorted(nums)))}</sup>'
s = re.sub(r' <sup>([0-9][0-9,–-]*)</sup>', renum, s)
# bare reference numbers in table cells ('as published 31', 'ref. 32')
def bare(m):
    n = int(m.group(2))
    if n not in order: order.append(n)
    return f'{m.group(1)}{order.index(n) + 1}'
s = re.sub(r'(as published |ref\. )(\d+)(?!\d)', bare, s)


# content fixes (stale or internal wording carried over from the npj supplement)
FIXES = [
    ('Protocol experiments/bvsepath52/protocol.md was written',
     'The protocol (code/protocols/bvsepath52/protocol.md in the repository) was written'),
    ('With LiTraj pending, the first claim holds and the second is not established.',
     'With LiTraj included, ESB is better on two sets and ties on the third, so both claims hold (7 of the 1,681 LiTraj hops '
     'received no BVSE-path value for lack of a bond-valence parameter).'),
    ('<td colspan="9">pending: the nebDFT2k archive must be downloaded again</td>',
     '<td>1,674</td><td>0.62</td><td>0.49</td><td>+0.13 [0.08, 0.18]</td><td>ESB better</td><td>76.5 / 70.6</td>'
     '<td>0.46 / 0.18</td><td>0.35</td><td>0.60</td>'),
    ('intervals resample structures (UMA, 2,000 draws) or compositions (literature, 5,000 draws)',
     'intervals resample structures (UMA, 2,000 draws), compositions (literature, 5,000 draws) or materials (LiTraj, 5,000 draws)'),
    ('<tr><td>Literature</td><td>Mg</td><td>104</td><td>0.63</td><td>0.11</td><td>0.12</td><td>0.60</td></tr>',
     '<tr><td>Literature</td><td>Mg</td><td>104</td><td>0.63</td><td>0.11</td><td>0.12</td><td>0.60</td></tr>'
     '<tr><td>LiTraj</td><td>Li</td><td>1,674</td><td>0.62</td><td>0.49</td><td>0.35</td><td>0.60</td></tr>'),
    ('frozen on the discovery subset in that round', 'frozen on the discovery subset at that stage'),
    ('S4 of ref. 10', 'ref. 10, its Table S4'),
    ('(S4; n = 100', '(ref. 10, its Table S4; n = 100'),
]
for a, b in FIXES:
    assert a in s, a
    s = s.replace(a, b)

refs = '<h2>References</h2><div class="refs">' + ''.join(f'<p>({i}) {NPJREF[n]}</p>' for i, n in enumerate(order, 1)) + '</div>'
s = s.replace('</body>', refs + '</body>')
s = s.replace('@page { size: A4;', '@page { size: letter; @bottom-center { content: "S-" counter(page); font-size: 9pt; } ')
(HERE/'si_part1.html').write_text(s, encoding='utf-8')
print('references', len(order), [(i + 1, n) for i, n in enumerate(order)])

# PDF and merge (run after compiling si_addendum.tex):
#   chrome --headless --no-sandbox --no-pdf-header-footer --print-to-pdf=si_part1.pdf file://$PWD/si_part1.html
#   pdfunite si_part1.pdf si_addendum.pdf supporting_information.pdf
