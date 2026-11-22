"""Bulk/total standard v1: assign every measurement record a bulk/total status and a grain-boundary risk tier.

Flags only; no label is edited or removed. Rules were fixed before looking at model errors.

Evidence levels, applied in order (first match wins for `bt_label`):
  E1 source_field     the source database states the type (OBELiX IC(Bulk)/IC(Total) equal to the main label)
  E2 paper_verified   checked against the original paper (oxide_consistent_v1/curation_pilot.csv)
  E3 no_grain_boundary  glass (not glass-ceramic) or single crystal: bulk = total by definition
  E4 same_doi_pair    same composition + same DOI carried at RT by two records whose values differ by
                      0.05-2 dex, in a family where grain boundaries matter: lower = probable total.
                      (The mirror rule 'higher = probable bulk' was tested and dropped: 1/4 correct.)
  none                unknown

Grain-boundary risk tier (expected log10(bulk/total) if the type is unknown), by structural family:
  none        glass, single crystal
  low_assumed sulfides, halides, hydrides (soft, cold-pressed; assumed small, NOT calibrated here)
  medium      garnet (calibrated on OBELiX pairs)
  high        NASICON, perovskite, anti-perovskite, glass-ceramic, LISICON and other oxide ceramics
  unassessed  nitrides, other, or no family information
"""
import json
import re
import numpy as np
import pandas as pd
from .common import ROOT

UNI = ROOT/'data/processed/unified'
OUT = ROOT/'data/processed/bulk_total_v1'
PILOT = ROOT/'data/raw/primary_sources/oxide_consistent_v1/curation_pilot.csv'

SOFT = {'argyrodite', 'lgps', 'thio-lisicon', 'thio-phosphate', 'sulfide', 'halide', 'chloride',
        'bromide', 'iodide', 'hydride', 'li7p3s11', 'thiophosphate'}
GARNET = {'garnet', 'garnet-like'}
HIGH = {'nasicon', 'perovskite', 'anti-perovskite', 'antiperovskite', 'glass-ceramic', 'lisicon',
        'oxide', 'rocksalt', 'olivine', 'zircon', 'phenakite', 'phosphate', 'molybdate',
        'borophosphate', 'lanthanumlithiumoxide', 'lysonite', 'spinel', 'silicate', 'borate',
        'tungstate', 'germanate', 'vanadate', 'niobate', 'tantalate', 'titanate'}
NUM_FAMILY_GAP = 0.05   # dex: below this two values are treated as the same number
MAX_FAMILY_GAP = 2.0    # dex: above this a same-paper gap is more likely an error than bulk vs total


def norm_family(x):
    if pd.isna(x): return ''
    s = str(x).strip().lower()
    s = re.sub(r's$', '', s) if s not in {'glass'} else s
    return s


def family_group(fam, chem):
    if fam == 'glass': return 'glass'
    if fam in SOFT: return 'soft'
    if fam in GARNET: return 'garnet'
    if fam in HIGH: return 'oxide_ceramic'
    if fam in {'', 'other'}:
        if chem.startswith('sulfide') or chem.startswith('halide') or chem.startswith('hydride'): return 'soft'
        if chem.startswith('oxide'): return 'oxide_ceramic'
        return 'unassessed'
    if chem.startswith('oxide'): return 'oxide_ceramic'
    if chem.startswith('sulfide') or chem.startswith('halide'): return 'soft'
    return 'unassessed'


RISK = {'glass': 'none', 'soft': 'low_assumed', 'garnet': 'medium', 'oxide_ceramic': 'high', 'unassessed': 'unassessed'}


def pilot_labels():
    """record_id -> (label, doi) from the paper-verified curation pilot; ranges like obelix:ldx..1dm are skipped."""
    p = pd.read_csv(PILOT)
    lab = {}
    for r in p.itertuples():
        d = str(r.decision)
        if d.startswith('accept_bulk'): default = 'bulk'
        elif d.startswith('reject_for_bulk_set'): default = 'total'
        else: continue
        for tok in re.split(r'[;,]', str(r.records)):
            tok = tok.strip()
            m = re.match(r'^((?:obelix|mchaffie|liion|laskowski):[0-9a-z]+)\s*(\(.*\))?', tok)
            if not m or '..' in tok: continue
            note = (m.group(2) or '').lower()
            if 'not bulk' in note: label = 'total'
            elif 'bulk' in note: label = 'bulk'
            else: label = default
            lab[m.group(1)] = (label, r.doi)
    return lab


def main():
    d = pd.read_csv(UNI/'measurement_records.csv', low_memory=False)
    d['fam'] = d.structural_family_raw.map(norm_family)
    d['family_group'] = [family_group(f, str(c)) for f, c in zip(d.fam, d.chemistry_class.fillna(''))]
    d['gb_risk'] = d.family_group.map(RISK)
    d['bt_label'] = 'unknown'
    d['bt_evidence'] = 'none'
    d['bt_note'] = ''

    # E1 source field
    b = pd.to_numeric(d.bulk_sigma_raw, errors='coerce'); t = pd.to_numeric(d.total_sigma_raw, errors='coerce')
    v = d.sigma_value_S_cm
    close = lambda a: (a.notna() & v.notna() & (np.abs(np.log10(a/v)) < 0.005))
    is_t, is_b = close(t), close(b) & ~close(t)
    d.loc[is_t, ['bt_label', 'bt_evidence']] = ['total', 'source_field']
    d.loc[is_b, ['bt_label', 'bt_evidence']] = ['bulk', 'source_field']
    ct = d.conductivity_type.fillna('unknown')
    m = (d.bt_evidence == 'none') & ct.isin(['bulk', 'total'])
    d.loc[m, 'bt_label'] = ct[m]; d.loc[m, 'bt_evidence'] = 'source_field'

    # E2 paper verified
    pl = pilot_labels()
    for rid, (lab, doi) in pl.items():
        m = (d.record_id == rid) & (d.bt_evidence == 'none')
        d.loc[m, ['bt_label', 'bt_evidence', 'bt_note']] = [lab, 'paper_verified', f'curation pilot {doi}']

    # E3 no grain boundary
    single = d.source_note.fillna('').str.contains('single crystal', case=False)
    m = (d.bt_evidence == 'none') & ((d.family_group == 'glass') | single)
    d.loc[m, ['bt_label', 'bt_evidence']] = ['bulk_equals_total', 'no_grain_boundary']
    d.loc[single, 'gb_risk'] = 'none'

    # E4 same-DOI pairs at RT, only where grain boundaries matter
    rt = d[(d.reported_rt == True) & d.sigma_value_S_cm.notna() & (d.sigma_relation.fillna('=') == '=')
           & d.doi_normalized.notna() & d.family_group.isin(['garnet', 'oxide_ceramic'])]
    roles = {}
    pair_rows = []
    for (comp, doi), g in rt.groupby(['composition_key', 'doi_normalized']):
        vals = g.log10_sigma_S_cm.values
        if len(g) < 2 or np.ptp(vals) <= NUM_FAMILY_GAP or np.ptp(vals) > MAX_FAMILY_GAP: continue
        hi, lo = vals.max(), vals.min()
        for r in g.itertuples():
            if r.log10_sigma_S_cm >= hi - NUM_FAMILY_GAP: roles.setdefault(r.record_id, set()).add('hi')
            elif r.log10_sigma_S_cm <= lo + NUM_FAMILY_GAP: roles.setdefault(r.record_id, set()).add('lo')
            else: roles.setdefault(r.record_id, set()).add('mid')
        pair_rows.append({'composition_key': comp, 'doi': doi, 'n_records': len(g), 'gap_dex': round(float(np.ptp(vals)), 3),
                          'datasets': ';'.join(sorted(set(g.dataset))), 'records': ';'.join(g.record_id)})
    # validate the pair rule on records whose type is already known (E1/E2), before assigning anything
    known = d.set_index('record_id').loc[lambda x: x.bt_evidence.isin(['source_field', 'paper_verified']), 'bt_label']
    val = pd.DataFrame([(rid, known[rid], '+'.join(sorted(rs))) for rid, rs in roles.items() if rid in known.index],
                       columns=['record_id', 'known', 'role'])
    pair_validation = pd.crosstab(val.known, val.role).to_dict() if len(val) else {}
    # v1 result: lo -> total 13/15, hi -> bulk 1/4. Only the 'lo -> probable_total' half is used;
    # a higher same-paper value is often another sample or temperature, not bulk.
    for rid, rs in roles.items():
        m = (d.record_id == rid) & (d.bt_evidence == 'none')
        if rs == {'lo'}: d.loc[m, ['bt_label', 'bt_evidence']] = ['probable_total', 'same_doi_pair']
        elif rs == {'hi'}: d.loc[m, 'bt_note'] = 'higher of a same-DOI pair; bulk NOT inferred (rule failed validation)'
        else: d.loc[m, 'bt_note'] = 'same-DOI values differ but role ambiguous (3+ values or mixed)'

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ['record_id', 'dataset', 'formula_raw', 'composition_key', 'doi_normalized', 'sigma_value_S_cm', 'reported_rt',
            'eligible_reported_rt_candidate', 'structural_family_raw', 'chemistry_class', 'family_group', 'gb_risk',
            'bt_label', 'bt_evidence', 'bt_note']
    d[cols].to_csv(OUT/'record_bulk_total.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(OUT/'same_doi_pairs.csv', index=False)

    # calibration: OBELiX records carrying both values
    o = d[b.notna() & t.notna()].copy()
    o['gap'] = np.log10(b[o.index]/t[o.index])
    calib = o.groupby('family_group').gap.agg(['count', 'median', lambda s: s.quantile(0.9), 'max']).round(3)
    calib.columns = ['n', 'median_dex', 'p90_dex', 'max_dex']
    # which value other databases carry for those records (same composition + DOI)
    carry = []
    oth = d[d.dataset != 'obelix']
    for _, r in o.iterrows():
        for _, x in oth[(oth.composition_key == r.composition_key) & (oth.doi_normalized == r.doi_normalized)].iterrows():
            if pd.isna(x.sigma_value_S_cm): continue
            db_, dt_ = abs(np.log10(x.sigma_value_S_cm/b[r.name])), abs(np.log10(x.sigma_value_S_cm/t[r.name]))
            carry.append({'dataset': x.dataset, 'carries': 'bulk' if db_ < dt_ - 0.01 else 'total' if dt_ < db_ - 0.01 else 'tie',
                          'doi': r.doi_normalized})
    carry = pd.DataFrame(carry)
    carry_tab = carry.groupby(['dataset', 'carries']).agg(records=('doi', 'size'), papers=('doi', 'nunique')).reset_index()

    rtc = d[d.eligible_reported_rt_candidate == True]
    summ = {
        'all_records': len(d), 'rt_candidates': len(rtc),
        'bt_label_all': d.bt_label.value_counts().to_dict(),
        'bt_label_rt': rtc.bt_label.value_counts().to_dict(),
        'bt_evidence_rt': rtc.bt_evidence.value_counts().to_dict(),
        'gb_risk_rt': rtc.gb_risk.value_counts().to_dict(),
        'gb_risk_rt_unknown_only': rtc[rtc.bt_label == 'unknown'].gb_risk.value_counts().to_dict(),
        'family_group_rt': rtc.family_group.value_counts().to_dict(),
        'same_doi_pair_groups': len(pair_rows),
        'same_doi_rule_validation_known_vs_role': pair_validation,
        'same_doi_rule_validation_papers': int(d[d.record_id.isin(val.record_id)].doi_normalized.nunique()) if len(val) else 0,
        'calibration_obelix_pairs': calib.reset_index().to_dict('records'),
        'bulk_ge_total_in_all_pairs': bool((o.gap >= 0).all()),
        'other_databases_carry': carry_tab.to_dict('records'),
    }
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
    print(o.groupby(['family_group', 'fam']).gap.describe().round(3).to_string())


if __name__ == '__main__':
    main()
