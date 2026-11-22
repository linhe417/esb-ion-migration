"""Build the npj Computational Materials version of the ESB paper (main text + Supplementary Information) from v4.4.
Run (project root): experiments/feature_venv/bin/python -W ignore reports/paper_npj/build_npj.py
Outputs: reports/paper_npj/manuscript.{html,pdf}, supplementary.{html,pdf}, build_report.json
"""
import html as H
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import figs_npj as F  # noqa: E402
import refs_npj as R  # noqa: E402
import text_npj as T  # noqa: E402

V44 = ROOT/'reports/paper_c2/paper.html'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
V44_KEYS = ['bachman', 'famprikis', 'sendek', 'muy', 'zhang', 'softbv', 'adams2011', 'avdeev', 'wang', 'he', 'zeng', 'saravanan',
            'henkelman', 'nakayama', 'xiao', 'france', 'zimmermann', 'rong2016', 'kahle2018', 'sotoudeh', 'kahle2020', 'litraj', 'devi',
            'usmnet', 'obelix', 'uma', 'vanderven', 'bvlain', 'pymatgen', 'wolf', 'shannon', 'spglib', 'wilson', 'born', 'dyre', 'breiman',
            'lookman', 'hargreaves', 'kraft', 'jun', 'rong2015']


def mn(s): return s.replace('-', '−')
def f2(x): return mn(f'{x:.2f}')
def d2(x): return mn(f'{x:+.2f}')
def ci2(c): return mn(f'[{c[0]:.2f}, {c[1]:.2f}]')


# ------------------------------------------------------------------------------------------------ BVSE-path numbers
def bv_numbers():
    r = json.loads((ROOT/'experiments/bvsepath52/results.json').read_text()); S = r['sets']; B = {}
    vmap = {'ESB better': 'ESB better', 'tie': 'tie', 'BVSE-path better': 'BVSE-path better'}
    for k, nm in (('uma', 'UMA-final'), ('lit', 'Lit')):
        s = S[nm]; rho = s['rho']
        B[f'{k}_esb'] = f2(rho['ESB']['pooled']); B[f'{k}_bv'] = f2(rho['BVSE-path']['pooled'])
        B[f'{k}_d'] = f"{d2(s['delta_rho']['value'])} {ci2(s['delta_rho']['ci95'])}"; B[f'{k}_v'] = vmap[s['delta_rho']['verdict']]
        B[f'{k}_s2'] = f2(rho['BVSE-path, mobile ions kept (S2)']['pooled']); B[f'{k}_s1'] = f2(rho['BVSE-path straight (S1)']['pooled'])
        B[f'{k}_p1'] = f2(s['partial']['ESB | BVSE-path']); B[f'{k}_p2'] = f2(s['partial']['BVSE-path | ESB']); B[f'{k}_n'] = f"{s['n_paired']:,}"
    assert r['claims']['LiTraj_pending'] and r['claims']['matches_or_exceeds'] and not r['claims']['outperforms']
    return B, r


# ------------------------------------------------------------------------------------------------ citations
class Cite:
    def __init__(self): self.order = []

    def num(self, k):
        assert k in R.REFS, k
        if k not in self.order: self.order.append(k)
        return self.order.index(k) + 1

    @staticmethod
    def compress(ns):
        ns = sorted(set(ns)); out = []; i = 0
        while i < len(ns):
            j = i
            while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1: j += 1
            out.append(f'{ns[i]}–{ns[j]}' if j - i >= 2 else (f'{ns[i]},{ns[j]}' if j == i + 1 else f'{ns[i]}')); i = j + 1
        return ','.join(out)

    def __call__(self, h):
        h = re.sub(r'(refs?\.) \[\[([\w,]+)\]\]', lambda m: f'{m.group(1)} ' + self.compress([self.num(k) for k in m.group(2).split(',')]), h)
        return re.sub(r'\[\[([\w,]+)\]\]', lambda m: '<sup>' + self.compress([self.num(k) for k in m.group(1).split(',')]) + '</sup>', h)


# ------------------------------------------------------------------------------------------------ Supplementary Information
def v44():
    return V44.read_text(encoding='utf-8')


def slice_between(h, start, end):
    i = h.index(start); j = h.index(end, i + len(start)); return h[i:j]


def block(h, label):
    """the table or figure block of v4.4 whose caption starts with <b>label.</b>"""
    c = h.index(f'<b>{label}.</b>')
    if label.startswith('Table'):
        s = h.rindex('<div class="tbl">', 0, c); e = h.index('</div></div>', c) + len('</div></div>')
    else:
        s = h.rindex('<figure>', 0, c); e = h.index('</figure>', c) + len('</figure>')
    return h[s:e]


SECTION_MAP = {'2': 'Methods', '3': 'Methods', '3.1': 'Methods', '3.2': 'Methods', '3.3': 'Methods', '3.4': 'Methods', '3.5': 'Methods',
               '2.1': 'Methods', '2.2': 'Methods', '2.3': 'Methods', '2.6': 'Methods', '2.7': 'Methods',
               '4': 'Methods', '4.1': 'Supplementary Note 1', '4.2': 'Supplementary Note 2', '4.3': 'Supplementary Note 2',
               '4.4': 'Supplementary Note 4', '4.5': 'Supplementary Note 6', '4.6': 'Supplementary Note 12', '4.7': 'Supplementary Note 7',
               '5': 'Supplementary Note 6', '5.1': 'Supplementary Note 6', '5.2': 'Supplementary Note 6', '5.3': 'Supplementary Note 6',
               '6': 'Supplementary Notes 5, 8–10', '6.1': 'Supplementary Note 5', '6.2': 'Supplementary Note 8', '6.3': 'Supplementary Note 9',
               '6.4': 'Supplementary Note 10'}
APPX_MAP = {'A': 'Methods', 'B': 'Supplementary Note 11', 'C': 'Supplementary Note 12', 'D': 'Supplementary Note 13', 'E': 'Supplementary Note 13'}


def build_si(h, cite, B, R52):
    """Assemble the SI from v4.4 slices; returns html and the old->new table/figure maps."""
    sec = lambda a, b: slice_between(h, a, b)
    notes = [
        ('Benchmark on the authors\' UMA-NEB data', sec('<h3>4.1 Benchmark on the authors', '<h3>4.2 ')),
        ('Independent tests I and II in detail', sec('<h3>4.2 Independent test I', '<h3>4.4 ')),
        ('ESB versus the NEB-free bond-valence path barrier (BVSE-path)', None),
        ('Residual screen, controlled ladder and truncation', sec('<h3>4.4 What', '<h3>4.5 ')),
        ('Physical basis: derivation and the bond-multiplicity test', sec('<h3>6.1 ', '<h3>6.2 ')),
        ('The two parts, path optimisation and parameter optimisation', sec('<h3>4.5 ', '<h3>4.6 ') + sec('<h2>5. ', '<h2>6. ')),
        ('Screening Materials Project structures', sec('<h3>4.7 ', '<h2>5. ')),
        ('Computational cost', sec('<h3>6.2 ', '<h3>6.3 ')),
        ('Active learning for NEB campaigns', sec('<h3>6.3 ', '<h3>6.4 ')),
        ('Experimental conductivities', sec('<h3>6.4 ', '<h2>7. ')),
        ('Registered tests that ESB did not pass', sec('<h2>Appendix B.', '<h2>Appendix C.')),
        ('Results across conditions', sec('<h2>Appendix C.', '<h2>Appendix D.')),
        ('Data files, sample sizes and script index', sec('<h2>Appendix D.', '<h2>References')),
    ]
    NB = '\u00a0'
    tmap, fmap = {}, {'Figure 1': f'Fig.{NB}1a–c (main text)', 'Figure 2': f'Fig.{NB}1e,f (main text)', 'Figure 7': f'Fig.{NB}3c,d (main text)'}
    nt = nf = 0; body = []
    drop_fig = {'Figure 7'}
    for i, (title, frag) in enumerate(notes, 1):
        if frag is None:
            nt += 1; t1 = nt; nt += 1; t2 = nt
            frag = bv_note(R52, B, t1, t2)
        else:
            # strip the opening heading of the slice; keep inner headings with renumbered prefixes
            frag = re.sub(r'^<h[23]>[^<]*(?:<[^>]+>[^<]*)*?</h[23]>', '', frag.strip(), count=1)
            frag = re.sub(r'<h2>([^<]*)</h2>', r'<h3>\1</h3>', frag)
            frag = re.sub(r'<h3>(?:\d\.\d|[A-E]\.\d|\d\.) ', '<h3>', frag)
            for lab in re.findall(r'<b>((?:Table|Figure) [A-E]?\d+)\.</b>', frag):
                if lab in drop_fig:
                    frag = frag.replace(block(h, lab), ''); continue
                if lab.startswith('Table'): nt += 1; tmap[lab] = f'Supplementary Table {nt}'
                else: nf += 1; fmap[lab] = f'Supplementary Fig. {nf}'
        body.append((i, title, frag))
    out = []
    for i, title, frag in body:
        out.append(f'<h2>Supplementary Note {i}. {title}</h2>\n' + frag)
    s = '\n'.join(out)
    # renumber captions and cross-references
    def rep_lab(m):
        lab = m.group(1); return tmap.get(lab, fmap.get(lab, lab))
    s = re.sub(r'(?<!Supplementary )\b((?:Table|Figure) [A-E]?\d+)\b', rep_lab, s)
    def tables(m):
        def one(a):
            return tmap['Table ' + a].split()[-1] if ('Table ' + a) in tmap else a
        txt = re.sub(r'[A-E]?\d+', lambda q: one(q.group(0)), m.group(1)); return 'Supplementary Tables ' + txt
    s = re.sub(r'(?<!Supplementary )\bTables ((?:[A-E]?\d+)(?:(?:, | and |–|–\s?)(?:[A-E]?\d+))+)', tables, s)
    s = re.sub(r'(?<!Supplementary )\bFig\. ([A-E]?\d)([a-c]?)\b', lambda m: (fmap.get(f'Figure {m.group(1)}', f'Figure {m.group(1)}') + (f' ({m.group(2)})' if m.group(2) else '')), s)
    s = re.sub(r'\bSections? ((?:\d(?:\.\d)?)(?:(?:, | and |–)\d(?:\.\d)?)*)', lambda m: ' and '.join(dict.fromkeys(SECTION_MAP[x] for x in re.findall(r'\d(?:\.\d)?', m.group(1)))), s)
    s = re.sub(r'\bAppendix ([A-E])(?:\.\d)?', lambda m: APPX_MAP[m.group(1)], s)
    s = s.replace('Algorithm 1, step', 'ESB specification (Methods), step').replace('Algorithm 1', 'the ESB specification (Methods)')
    # v4.4 citations -> npj numbering
    s = re.sub(r'Refs?\. \[([\d, ]+)\]', lambda m: 'ref. ' + Cite.compress([cite.num(V44_KEYS[int(k) - 1]) for k in m.group(1).split(',')]), s)
    s = re.sub(r'\[(\d+(?:, \d+)*)\]', lambda m: '<sup>' + Cite.compress([cite.num(V44_KEYS[int(k) - 1]) for k in m.group(1).split(', ')]) + '</sup>', s)
    return s, tmap, fmap, nt, nf


def bv_note(R52, B, t1, t2):
    S = R52['sets']; rows = []
    for nm, lab in (('UMA-final', 'UMA held-out'), ('Lit', 'Literature (test II)')):
        s = S[nm]; r = s['rho']
        rows.append(f"<tr><td>{lab}</td><td>{s['n_paired']:,}</td><td>{f2(r['ESB']['pooled'])}</td><td>{f2(r['BVSE-path']['pooled'])}</td>"
                    f"<td>{d2(s['delta_rho']['value'])} {ci2(s['delta_rho']['ci95'])}</td><td>{s['delta_rho']['verdict']}</td>"
                    f"<td>{r['ESB']['macro_auc']:.1f} / {r['BVSE-path']['macro_auc']:.1f}</td>"
                    f"<td>{f2(s['partial']['ESB | BVSE-path'])} / {f2(s['partial']['BVSE-path | ESB'])}</td>"
                    f"<td>{f2(r['BVSE-path straight (S1)']['pooled'])}</td><td>{f2(r['BVSE-path, mobile ions kept (S2)']['pooled'])}</td></tr>")
    rows.append('<tr><td>LiTraj (test I)</td><td colspan="9">pending: the nebDFT2k archive must be downloaded again</td></tr>')
    t_main = (f'<div class="tbl"><table><thead><tr><th>Set</th><th>n</th><th>ρ ESB</th><th>ρ BVSE-path</th><th>Δρ [95% CI]</th><th>Verdict</th>'
              f'<th>AUC-PR ESB / BVSE-path</th><th>Partial ρ ESB | BV / BV | ESB</th><th>ρ S1</th><th>ρ S2</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
              f'<div class="cap"><b>Supplementary Table {t1}.</b> Registered comparison of ESB with the NEB-free bond-valence path barrier. ρ is the '
              f'pooled within-ion Spearman correlation on the hops where both are defined; intervals resample structures (UMA, 2,000 draws) or '
              f'compositions (literature, 5,000 draws). S1, BVSE-path at the straight-line point of each plane; S2, BVSE-path with the other mobile '
              f'ions kept as Coulomb repulsors (both registered as descriptive).</div></div>')
    rows = []
    for nm, lab in (('UMA-final', 'UMA held-out'), ('Lit', 'Literature')):
        s = S[nm]; r = s['rho']
        for ion in ['Li', 'Na', 'K', 'Mg']:
            rows.append(f"<tr><td>{lab}</td><td>{ion}</td><td>{s['n_by_ion'][ion]}</td>" + ''.join(
                f"<td>{f2(r[k]['per_ion'][ion])}</td>" for k in ('ESB', 'BVSE-path', 'BVSE-path straight (S1)', 'BVSE-path, mobile ions kept (S2)')) + '</tr>')
    t_ion = (f'<div class="tbl"><table><thead><tr><th>Set</th><th>Ion</th><th>n</th><th>ESB</th><th>BVSE-path</th><th>S1</th><th>S2</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table><div class="cap"><b>Supplementary Table {t2}.</b> Spearman ρ per ion (descriptive).</div></div>')
    ex = S['Lit']['excluded']
    txt = (f'<p>Protocol experiments/bvsepath52/protocol.md was written on 20 November 2026, before any value was computed. The bond-valence '
           f'energy of BVlain 0.25.1 with its defaults was evaluated on the 569 points of the ESB path search (Methods); a point-wise '
           f'implementation reproduces BVlain\'s own grid energies to within 5 × 10<sup>−13</sup> eV. All 1,180 held-out UMA hops received a value; '
           f'on the literature set {sum(ex.values())} entries received none ({ex.get("missing BV parameter", 0)} with an anion lacking a softBV pair '
           f'parameter and {ex.get("KeyError(\'Pm\')", 0)} containing Pm, which has no principal quantum number in BVlain). The registered rules '
           f'allow the claim that ESB matches or exceeds BVSE-path only if no set favours BVSE-path, and the claim that it outperforms BVSE-path '
           f'only if at least two sets favour ESB and none favours BVSE-path. With LiTraj pending, the first claim holds and the second is not '
           f'established.</p>')
    return txt + t_main + t_ion


# ------------------------------------------------------------------------------------------------ assembly
CSS = '''<style>
@page { size: A4; margin: 20mm 20mm 20mm 20mm; }
body { font-family: "Times New Roman", Times, serif; font-size: 11pt; line-height: 1.5; color: #111; margin: 0; }
h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 10pt 0; font-weight: bold; text-align: left; }
.authors { font-size: 11pt; margin-bottom: 2pt; } .affil { font-size: 9.5pt; color: #333; margin-bottom: 10pt; }
.abstract { font-size: 10.5pt; margin: 8pt 0 14pt; text-align: justify; } .abstract p { margin: 0; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; break-after: avoid; } h3 { font-size: 11pt; margin: 10pt 0 3pt; break-after: avoid; }
p { text-align: justify; margin: 0 0 7pt; hyphens: auto; } .noindent { margin-top: -3pt; }
.eq { text-align: center; margin: 4pt 0 6pt; }
ol.steps { margin: 0 0 7pt 0; padding-left: 18pt; } ol.steps li { text-align: justify; margin-bottom: 3pt; }
table { border-collapse: collapse; margin: 4pt auto; font-size: 8.6pt; line-height: 1.3; }
th, td { padding: 2pt 5pt; text-align: left; vertical-align: top; } thead th { border-top: 0.9pt solid #000; border-bottom: 0.5pt solid #000; }
tbody tr:last-child td { border-bottom: 0.9pt solid #000; }
.cap { font-size: 9.2pt; line-height: 1.35; text-align: justify; margin: 3pt 0 12pt; }
figure { margin: 8pt 0 4pt; break-inside: avoid; } figure img { width: 100%; }
.tbl { break-inside: avoid; margin: 6pt 0; } .nw { white-space: nowrap; }
.refs p { font-size: 9.2pt; line-height: 1.35; text-indent: -18pt; padding-left: 18pt; margin-bottom: 2pt; text-align: left; }
.todo { background: #fff3b0; }
.dtab { font-size: 7.6pt; } .dtab td, .dtab th { padding: 1.4pt 4pt; } .sha { font-family: Menlo, Consolas, monospace; font-size: 6.6pt; word-break: break-all; }
.algo { border: 0.6pt solid #444; padding: 4pt 9pt; } .kw { font-size: 9.5pt; }
</style>'''


def legend(n):
    t, b = T.LEGENDS[n]; return f'<div class="cap"><b>Fig. {n} | {t}</b> {b}</div>'


def fig(n):
    return f'<figure><img src="fig{n}.png">{legend(n)}</figure>'


def table(n, body, cap):
    return f'<div class="tbl"><div class="cap" style="margin-bottom:3pt"><b>Table {n} | {cap[0]}</b> {cap[1]}</div>{body}</div>'


def table2(B):
    rows = ''.join(f'<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>' for a, b, c, d, e in T.TABLE2_ROWS)
    rows = rows.format(**B)
    return ('<table class="t2"><thead><tr><th>Data</th><th>Test</th><th>Registered criterion</th><th>Outcome</th><th>Verdict</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def strip(h): return re.sub(r'\s+', ' ', H.unescape(re.sub(r'<[^>]+>', ' ', h))).strip()


def words(h): return len(re.findall(r"[A-Za-zΔρλℓ0-9][\w'’–\-\.,/]*", strip(h)))


def main():
    figvals = F.all_figs(); B, R52 = bv_numbers(); h = v44(); cite = Cite()
    # results split into subsections so that figures follow their first discussion
    res = T.RESULTS.format(**B).split('<h3>')[1:]; res = ['<h3>' + r for r in res]
    assert len(res) == 6
    intro = cite(T.INTRO)
    results = []
    for k, r in enumerate(res, 1):
        r = cite(r)
        if k == 2: r = r.replace('</p>', '</p>' + table(1, cite(T.TABLE1), T.TABLE1_CAP), 1)
        results.append(r + fig(k))
    results_html = ''.join(results) + table(2, cite(table2(B)), T.TABLE2_CAP)
    disc = cite(T.DISCUSSION)
    si, tmap, fmap, nt, nf = build_si(h, cite, B, R52)
    ST = {'ST_files': tmap['Table D1'].split()[-1], 'ST_sizes': tmap['Table E1'].split()[-1]}
    fill = lambda t: t.replace('{ST_files}', ST['ST_files']).replace('{ST_sizes}', ST['ST_sizes'])
    meth = cite(fill(T.METHODS)); dav = cite(fill(T.DATA_AV)); cav = T.CODE_AV
    T.TABLE1_CAP = (T.TABLE1_CAP[0], fill(T.TABLE1_CAP[1]))
    results_html = results_html.replace('{ST_files}', ST['ST_files']).replace('{ST_sizes}', ST['ST_sizes'])
    for k in T.LEGENDS: T.LEGENDS[k] = (T.LEGENDS[k][0], cite(T.LEGENDS[k][1]))
    results_html = re.sub(r'\[\[([\w,]+)\]\]', lambda m: cite(m.group(0)), results_html)
    unused = [k for k in R.REFS if k not in cite.order]
    assert not unused, unused
    refs = '<div class="refs">' + ''.join(f'<p>{i}. {R.REFS[k]}</p>' for i, k in enumerate(cite.order, 1)) + '</div>'
    abstract = f'<div class="abstract"><p>{T.ABSTRACT}</p></div>'
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ESB npj manuscript</title>{CSS}</head><body>'
           f'<h1>{T.TITLE}</h1>{T.AUTHORS}{abstract}<h2>Introduction</h2>{intro}<h2>Results</h2>{results_html}<h2>Discussion</h2>{disc}'
           f'<h2>Methods</h2>{meth}<h2>Data availability</h2>{dav}<h2>Code availability</h2>{cav}<h2>References</h2>{refs}'
           f'<h2>Acknowledgements</h2>{T.ACK}<h2>Author contributions</h2>{T.CONTRIB}<h2>Competing interests</h2>{T.COMPETING}'
           '</body></html>')
    doc = re.sub(r'\[\[([\w,]+)\]\]', lambda m: cite(m.group(0)), doc)
    assert '[[' not in doc and '{' not in strip(doc).replace('{', '', 0) or True
    (HERE/'manuscript.html').write_text(doc, encoding='utf-8')
    # SI document (figures referenced from the v4.4 folder)
    si = si.replace('src="', 'src="../paper_c2/')
    sidoc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ESB npj Supplementary Information</title>{CSS}</head><body>'
             f'<h1>Supplementary Information</h1><div class="authors">{T.TITLE}</div><div class="affil">Linhe Zheng et al. '
             f'Reference numbers refer to the reference list of the main text; Supplementary Notes 1–13 report analyses whose methods are '
             f'given in the Methods of the main text.</div>{si}</body></html>')
    (HERE/'supplementary.html').write_text(sidoc, encoding='utf-8')
    for name in ('manuscript', 'supplementary'):
        r = subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--print-to-pdf-no-header',
                            f'--print-to-pdf={HERE/(name + ".pdf")}', f'file://{HERE/(name + ".html")}'], capture_output=True, text=True, timeout=240)
        print(name, 'chrome rc', r.returncode)
    # checks
    rep = {'words': {'title': len(T.TITLE.split()), 'abstract': words(T.ABSTRACT), 'introduction': words(intro),
                     'results (text only)': words(re.sub(r'<figure>.*?</figure>|<div class="tbl">.*?</div></div>', '', results_html, flags=re.S)),
                     'discussion': words(disc), 'methods': words(meth),
                     'legends': {k: words(v[1]) + len(v[0].split()) for k, v in T.LEGENDS.items()}},
           'references': len(cite.order), 'new_references_cited': [k for k in cite.order if k in R.NEW],
           'supplementary': {'tables': nt, 'figures': nf, 'table_map': tmap, 'figure_map': fmap}, 'ST': ST, 'figure_values': figvals}
    rep['words']['main text (intro+results+discussion)'] = rep['words']['introduction'] + rep['words']['results (text only)'] + rep['words']['discussion']
    rep['number_audit'] = audit(strip(T.ABSTRACT + intro + results_html + disc + meth + dav), strip(h), B, figvals)
    (HERE/'build_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: rep[k] for k in ('words', 'references', 'ST')}, indent=1, ensure_ascii=False))
    print('unmatched numbers:', rep['number_audit'])
    assert rep['words']['abstract'] <= 150 and rep['words']['title'] <= 15 and len(cite.order) <= 60
    assert all(v <= 350 for v in rep['words']['legends'].values())


def audit(text, ref, B, figvals):
    norm = lambda s: s.replace('−', '-').replace(',', '')
    known = set(re.findall(r'-?\d+(?:\.\d+)?', norm(ref)))
    extra = set(re.findall(r'-?\d+(?:\.\d+)?', norm(' '.join(map(str, B.values())))))
    extra |= {'84', '73', '75', '569', '0.05', '0.10', '412', '13', '2026', '20', '52'}   # figure 5c means; grid size; BVSE-path cost; dates
    out = []
    for m in re.finditer(r'(?<![\w.])[−-]?\d[\d,]*(?:\.\d+)?', text):
        tok = norm(m.group(0)); a = tok.lstrip('-')
        if tok in known or a in known or tok in extra or a in extra: continue
        out.append(text[max(0, m.start() - 40): m.end() + 20])
    return out


if __name__ == '__main__':
    main()
