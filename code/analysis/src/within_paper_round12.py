"""Round 12 (pre-registered: experiments/within_paper/protocol.md): composition hypotheses tested inside papers.

Run: experiments/feature_venv/bin/python -W ignore -m src.within_paper_round12
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .common import ROOT, chemistry

OUT = ROOT/'experiments/within_paper'
ANIONS = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
PROPS = json.loads((OUT/'element_props.json').read_text())
NB = 5000
SEED = 61112
HYP = {'H1_Li_fraction': 0, 'H2a_cation_entropy': 1, 'H2b_anion_entropy': 1, 'H3_cation_size_mismatch': 1,
       'H4_volume_per_formula_unit': 1, 'H5_anion_electronegativity': -1}
CONTROLS = ['NEG_random_noise', 'POS_label_plus_noise_sd1', 'POS_label_plus_noise_sd2']


def parse(key):
    return {e: float(v) for e, v in (x.split(':') for x in key.split('|'))}


def entropy(fr):
    v = np.array([x for x in fr.values() if x > 0]); v = v/v.sum()
    return float(-(v*np.log(v)).sum()) if len(v) else 0.0


def comp_vars(key):
    c = parse(key)
    cat = {e: x for e, x in c.items() if e != 'Li' and e not in ANIONS}
    an = {e: x for e, x in c.items() if e in ANIONS}
    out = {'H1_Li_fraction': c.get('Li', 0.0),
           'H2a_cation_entropy': entropy(cat) if cat else np.nan,
           'H2b_anion_entropy': entropy(an) if an else np.nan}
    r = {e: PROPS.get(e, {}).get('average_ionic_radius_A') for e in cat}
    if cat and all(v for v in r.values()):
        w = np.array(list(cat.values())); w = w/w.sum(); rr = np.array([r[e] for e in cat]); rbar = (w*rr).sum()
        out['H3_cation_size_mismatch'] = float(np.sqrt((w*(1-rr/rbar)**2).sum()))
    else:
        out['H3_cation_size_mismatch'] = np.nan
    X = {e: PROPS.get(e, {}).get('pauling_X') for e in an}
    if an and all(v for v in X.values()):
        w = np.array(list(an.values())); w = w/w.sum(); out['H5_anion_electronegativity'] = float((w*np.array([X[e] for e in an])).sum())
    else:
        out['H5_anion_electronegativity'] = np.nan
    return out


def cell_volume(a, b, c, al, be, ga):
    al, be, ga = np.radians([al, be, ga])
    return a*b*c*np.sqrt(1 - np.cos(al)**2 - np.cos(be)**2 - np.cos(ga)**2 + 2*np.cos(al)*np.cos(be)*np.cos(ga))


def units():
    r = pd.read_csv(ROOT/'data/processed/unified/reported_rt_candidates.csv', low_memory=False)
    r = r[r.doi_normalized.notna() & r.composition_key.notna() & r.log10_sigma_S_cm.notna()].copy()
    z = r.source_payload_json.map(lambda s: pd.to_numeric(json.loads(s).get('Z'), errors='coerce') if isinstance(s, str) else np.nan)
    r['Z'] = np.where(r.dataset == 'obelix', z, np.nan)
    r['V_cell'] = cell_volume(r.lattice_a_A, r.lattice_b_A, r.lattice_c_A,
                              r.lattice_alpha_deg, r.lattice_beta_deg, r.lattice_gamma_deg)
    r['V_fu'] = r.V_cell/r.Z
    u = r.groupby(['doi_normalized', 'composition_key']).agg(
        log_sigma=('log10_sigma_S_cm', 'median'), n_source_rows=('record_id', 'size'),
        sources=('dataset', lambda s: ','.join(sorted(set(s)))), formula=('formula_normalized', 'first'),
        V_fu=('V_fu', 'median'), spacegroups=('space_group_number', lambda s: ','.join(sorted({str(int(x)) for x in s.dropna()})))
    ).reset_index()
    u['chemistry_class'] = u.composition_key.map(lambda k: chemistry(''.join(f'{e}{v}' for e, v in parse(k).items())))
    V = pd.DataFrame([comp_vars(k) for k in u.composition_key]); u = pd.concat([u, V], axis=1)
    n = u.groupby('doi_normalized').composition_key.transform('size')
    ncls = u.groupby('doi_normalized').chemistry_class.transform('nunique')
    keep = (n >= 3) & (ncls == 1)
    info = {'units_all': len(u), 'papers_ge3': int(u[n >= 3].doi_normalized.nunique()),
            'papers_excluded_mixed_class': int(u[(n >= 3) & (ncls > 1)].doi_normalized.nunique())}
    u = u[keep].reset_index(drop=True)
    # H4 only where every unit of the paper with a volume shares one space group
    sg = u[u.V_fu.notna()].groupby('doi_normalized').spacegroups.agg(lambda s: len(set(','.join(s).split(','))))
    bad = set(sg[sg > 1].index); u.loc[u.doi_normalized.isin(bad), 'H4_volume_per_formula_unit'] = np.nan
    u.loc[~u.doi_normalized.isin(bad), 'H4_volume_per_formula_unit'] = u.V_fu
    info['H4_papers_dropped_mixed_spacegroup'] = len(bad)
    rng = np.random.default_rng(SEED)
    u['NEG_random_noise'] = rng.normal(size=len(u))
    u['POS_label_plus_noise_sd1'] = u.log_sigma + rng.normal(0, 1, len(u))
    u['POS_label_plus_noise_sd2'] = u.log_sigma + rng.normal(0, 2, len(u))
    return u, info


def per_paper(u, var):
    rows = []
    for doi, g in u[u[var].notna()].groupby('doi_normalized'):
        if g[var].nunique() >= 3 and len(g) >= 3 and g.log_sigma.nunique() >= 2:
            rows.append({'doi': doi, 'n': len(g), 'rho': spearmanr(g[var], g.log_sigma).statistic,
                         'cls': g.chemistry_class.iloc[0]})
    return pd.DataFrame(rows)


def fixed_effect_rho(u, var):
    z = u[u[var].notna()].copy()
    z['x'] = z[var] - z.groupby('doi_normalized')[var].transform('mean')
    z['y'] = z.log_sigma - z.groupby('doi_normalized').log_sigma.transform('mean')
    return spearmanr(z.x, z.y).statistic


def summarise(p, ncomp, rng_seed=SEED):
    if len(p) < 5:
        return {'papers': len(p)}
    rho = p.rho.to_numpy(); w = (p.n - 2).to_numpy(float)
    rng = np.random.default_rng(rng_seed); idx = rng.integers(0, len(p), size=(NB, len(p)))
    b = rho[idx].mean(1); bw = (rho[idx]*w[idx]).sum(1)/w[idx].sum(1)
    a = 0.05/ncomp
    return {'papers': len(p), 'records': int(p.n.sum()), 'mean_rho': rho.mean(),
            'lo95': np.quantile(b, .025), 'hi95': np.quantile(b, .975),
            'lo_bonf': np.quantile(b, a/2), 'hi_bonf': np.quantile(b, 1-a/2),
            'weighted_mean_rho': (rho*w).sum()/w.sum(), 'w_lo95': np.quantile(bw, .025), 'w_hi95': np.quantile(bw, .975),
            'frac_positive': float((rho > 0).mean()), 'frac_negative': float((rho < 0).mean())}


def quad_li(u):
    z = u.copy()
    z['x'] = z.H1_Li_fraction - z.groupby('doi_normalized').H1_Li_fraction.transform('mean')
    z['y'] = z.log_sigma - z.groupby('doi_normalized').log_sigma.transform('mean')
    z['x2'] = z.x**2 - z.groupby('doi_normalized').x.transform(lambda s: (s**2).mean())
    papers = z.doi_normalized.unique(); g = {d: np.where(z.doi_normalized == d)[0] for d in papers}
    def fit(t):
        X = np.c_[z.x.to_numpy()[t], z.x2.to_numpy()[t]]; y = z.y.to_numpy()[t]
        return np.linalg.lstsq(X, y, rcond=None)[0]
    beta = fit(np.arange(len(z))); rng = np.random.default_rng(SEED); bs = []
    for _ in range(NB):
        t = np.concatenate([g[d] for d in rng.choice(papers, len(papers))]); bs.append(fit(t))
    bs = np.array(bs)
    return {'linear_coef': beta[0], 'quadratic_coef': beta[1], 'quad_lo95': np.quantile(bs[:, 1], .025),
            'quad_hi95': np.quantile(bs[:, 1], .975), 'note': 'Li fraction and log sigma demeaned within paper; quadratic < 0 means an interior optimum'}


def main():
    u, info = units()
    u.to_csv(OUT/'series_units.csv', index=False)
    rows, per = [], []
    for var in list(HYP) + CONTROLS:
        p = per_paper(u, var); p['variable'] = var; per.append(p)
        s = summarise(p, len(HYP))
        s.update({'variable': var, 'expected_sign': HYP.get(var, np.nan), 'fixed_effect_spearman': fixed_effect_rho(u, var),
                  'cross_paper_spearman_all_units': spearmanr(u[var], u.log_sigma, nan_policy='omit').statistic})
        if var in HYP:
            excl = s.get('lo_bonf', 0) > 0 or s.get('hi_bonf', 0) < 0
            sign_ok = HYP[var] == 0 or (HYP[var] > 0 and s.get('mean_rho', 0) > 0) or (HYP[var] < 0 and s.get('mean_rho', 0) < 0)
            s['supported'] = bool(excl and sign_ok)
        for cls in ['oxide / oxyanion', 'sulfide / thioanion']:
            q = p[p.cls == cls]
            if len(q) >= 5:
                s[f'{cls.split()[0]}_papers'] = len(q); s[f'{cls.split()[0]}_mean_rho'] = q.rho.mean()
                b = q.rho.to_numpy()[np.random.default_rng(SEED).integers(0, len(q), (NB, len(q)))].mean(1)
                s[f'{cls.split()[0]}_lo95'], s[f'{cls.split()[0]}_hi95'] = np.quantile(b, .025), np.quantile(b, .975)
        rows.append(s)
    R = pd.DataFrame(rows); R.to_csv(OUT/'results.csv', index=False)
    pd.concat(per).to_csv(OUT/'per_paper_rho.csv', index=False)
    info['H1_quadratic'] = quad_li(u)
    info['series_units'] = len(u); info['series_papers'] = int(u.doi_normalized.nunique())
    info['class_papers'] = u.drop_duplicates('doi_normalized').chemistry_class.value_counts().to_dict()
    info['supported'] = R[R.get('supported', False) == True].variable.tolist()
    (OUT/'summary.json').write_text(json.dumps(info, indent=1, default=float))
    pd.set_option('display.width', 250)
    cols = ['variable', 'expected_sign', 'papers', 'records', 'mean_rho', 'lo95', 'hi95', 'lo_bonf', 'hi_bonf', 'supported',
            'weighted_mean_rho', 'frac_positive', 'fixed_effect_spearman', 'cross_paper_spearman_all_units']
    print(R[cols].round(3).to_string(index=False))
    print(R[['variable'] + [c for c in R if c.startswith(('oxide', 'sulfide'))]].round(3).to_string(index=False))
    print(json.dumps(info, indent=1, default=float))


if __name__ == '__main__':
    main()
