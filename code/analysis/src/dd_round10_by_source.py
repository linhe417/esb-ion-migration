"""Round 10, exploratory E3 (protocol.md): Δd against each independently curated database's own RT label.

Run: experiments/feature_venv/bin/python -W ignore -m src.dd_round10_by_source
Δd values are the round-10 ones (experiments/dd_round10/results/dd_features.csv); only the label changes.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .common import ROOT
from .dd_round10_eval import FAST, group_boot, load_cohort, macro_aucpr

OUT = ROOT/'experiments/dd_round10/results'
TOL = 1e-3
NTEST = 8
LASK_OK = {'secondary_transcription_not_primary_verified', 'doi_missing_or_unparsed'}


def parse(key):
    return {e: float(v) for e, v in (x.split(':') for x in key.split('|'))} if isinstance(key, str) else None


def same_comp(a, b):
    return a is not None and b is not None and a.keys() == b.keys() and all(abs(a[e]-b[e]) <= TOL for e in a)


def source_tables():
    m = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', low_memory=False,
                    dtype={'source_record_id': str})
    out = {}
    for ds in ['liion', 'mchaffie']:
        out[ds] = m[(m.dataset == ds) & m.eligible_reported_rt_candidate.astype(bool)]
    l = m[(m.dataset == 'laskowski') & m.reported_rt.astype(bool) & (m.sigma_relation == '=')
          & m.sigma_value_S_cm.gt(0)]
    l = l[l.quality_flags.fillna('').map(lambda s: set(x for x in s.split(';') if x) <= LASK_OK)]
    out['laskowski'] = l
    for ds, t in out.items():
        t = t.copy(); t['comp'] = t.composition_key.map(parse)
        t['logs'] = np.log10(t.sigma_value_S_cm.astype(float))
        out[ds] = t[t.comp.notna() & np.isfinite(t.logs)]
    return out


def match(c, t):
    """Per cohort record: median label over matched source records, all (a) and different-DOI only (b)."""
    rows = []
    for _, r in c.iterrows():
        rc = parse(r.composition_key)
        hit = t[t.comp.map(lambda x: same_comp(rc, x))]
        diff = hit[hit.doi_normalized.fillna('') != r.doi_key]
        rows.append({'name': r['name'], 'n_all': len(hit), 'n_diffdoi': len(diff),
                     'y_all': hit.logs.median() if len(hit) else np.nan,
                     'y_diffdoi': diff.logs.median() if len(diff) else np.nan})
    return pd.DataFrame(rows)


def stats(z, ycol):
    z = z[z[ycol].notna()].reset_index(drop=True)
    if len(z) < 10 or z.leakage_group_id.nunique() < 5:
        return {'records': len(z), 'groups': z.leakage_group_id.nunique()}
    y = z[ycol].to_numpy(float); fast = (y >= FAST).astype(int)
    rho = spearmanr(z.dd_3D, y).statistic
    a = 0.05/NTEST
    bs = lambda f: group_boot(z, f)
    g = z.leakage_group_id.to_numpy(); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(61110); vals, vals_o = [], []
    for _ in range(5000):
        take = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); s = z.iloc[take]
        vals.append(spearmanr(s.dd_3D, s[ycol]).statistic); vals_o.append(spearmanr(s.dd_3D, s.log_target).statistic)
    vals, vals_o = np.array(vals), np.array(vals_o)
    out = {'records': len(z), 'groups': int(z.leakage_group_id.nunique()), 'fast_fraction': fast.mean(),
           'rho': rho, 'lo95': np.nanquantile(vals, .025), 'hi95': np.nanquantile(vals, .975),
           'lo_bonf': np.nanquantile(vals, a/2), 'hi_bonf': np.nanquantile(vals, 1-a/2),
           'rho_obelix_label_same_records': spearmanr(z.dd_3D, z.log_target).statistic,
           'obelix_lo95': np.nanquantile(vals_o, .025), 'obelix_hi95': np.nanquantile(vals_o, .975),
           'label_agreement_rho_vs_obelix': spearmanr(z.log_target, y).statistic,
           'median_abs_diff_vs_obelix_dex': float(np.median(np.abs(z.log_target - y)))}
    if 0 < fast.sum() < len(fast):
        out['macro_AUCPR'] = macro_aucpr(fast, -z.dd_3D.to_numpy(float))
        out['AUCPR_lo95'], out['AUCPR_hi95'] = bs(
            lambda s: macro_aucpr((s[ycol].to_numpy(float) >= FAST).astype(int), -s.dd_3D.to_numpy(float)))
    return out


def main():
    c = load_cohort().copy()
    f = pd.read_csv(OUT/'dd_features.csv', dtype={'name': str})
    c = c.merge(f, on='name', validate='one_to_one')[['name', 'composition', 'composition_key', 'doi_key',
                                                      'leakage_group_id', 'chemistry_class', 'log_target', 'dd_3D']]
    res = [{'source': 'obelix (round-10 label)', 'subset': 'all', **stats(c.assign(y=c.log_target), 'y')}]
    per = c[['name', 'composition', 'doi_key', 'chemistry_class', 'log_target', 'dd_3D']].copy()
    for ds, t in source_tables().items():
        mt = match(c, t)
        z = c.merge(mt, on='name')
        for sub, col in [('a_all_matched', 'y_all'), ('b_different_doi', 'y_diffdoi')]:
            res.append({'source': ds, 'subset': sub, **stats(z, col)})
        per = per.merge(mt.rename(columns={k: f'{ds}_{k}' for k in mt if k != 'name'}), on='name')
    R = pd.DataFrame(res)
    R['bonf_excludes_0'] = (R.lo_bonf > 0) | (R.hi_bonf < 0)
    R.to_csv(OUT/'exploratory_by_source.csv', index=False)
    per.to_csv(OUT/'exploratory_by_source_labels.csv', index=False)
    pd.set_option('display.width', 250)
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
