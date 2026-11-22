"""Round 13, phase 0 (pre-registered: experiments/transfer_desc/protocol.md):
NEB-free distance-contraction descriptors and their transfer across Li/Na/K/Mg on the UMA-NEB set.

Run: experiments/feature_venv/bin/python -W ignore -m src.transfer_round13
"""
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .common import ROOT
from .uma_neb_inventory import read_poscar

OUT = ROOT/'experiments/transfer_desc'
SI = ROOT/'experiments/uma_neb/si_csv'
ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
IONS = ['Li', 'Na', 'K', 'Mg']
R_ION = {'Li': 0.76, 'Na': 1.02, 'K': 1.38, 'Mg': 0.72}
THR = {'Li': 0.5, 'Na': 0.5, 'K': 0.5, 'Mg': 1.5}
ANION_R = {'O': 1.40, 'S': 1.84, 'Se': 1.98, 'Te': 2.21, 'F': 1.33, 'Cl': 1.81, 'Br': 1.96, 'I': 2.20, 'N': 1.46}
PROPS = json.loads((ROOT/'experiments/within_paper/element_props.json').read_text())
NS = 21
NB = 5000
SEED = 61113
DESC = ['dd_TS', 'dd_TS_cation', 'dd_TS_anion', 'dd_lin', 'dd_lin_cation', 'dd_lin_anion', 'ndd_lin', 'overlap_lin', 'hop_A']


def mic_dist(frac_pts, frac_x, lat):
    d = frac_pts - frac_x; d -= np.round(d)
    return np.linalg.norm(d @ lat, axis=-1)


def per_species_min(frac_all, sp, k, x, lat):
    """{element: nearest distance from position x to atoms of that element, atom k excluded}."""
    dist = mic_dist(frac_all, x, lat); dist[k] = np.inf
    out = {}
    for e in set(sp):
        m = sp == e
        if m.any(): out[e] = float(dist[m].min())
    return out


def dd_from(ref_is, ref_fs, mins, elements):
    vals = {e: (ref_is[e] + ref_fs[e])/2 - mins[e] for e in elements if e in ref_is and e in ref_fs and e in mins}
    if not vals: return np.nan
    return max(vals.values())


def path_record(z, icsd, path, energies, ion):
    imgs = {i: read_poscar(z.read(f'S1_data/{icsd}_{path}_{i}_relax').decode()) for i in range(7)}
    lat, f0, sp_list, _ = imgs[0]; f6 = imgs[6][1]; sp = np.array(sp_list)
    cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df)
    disp = np.linalg.norm(df @ lat, axis=1)
    k = int(cand[np.argmax(disp[cand])])
    xs, xf = f0[k], f0[k] + df[k]
    E = np.asarray(energies); t = int(np.argmax(E))
    rec = {'icsd': icsd, 'path': path, 'ion': ion, 'E_KRA': float(E.max() - (E[0] + E[6])/2), 'ts_image': t,
           'hop_A': float(disp[k]), 'n_atoms': len(sp)}
    els = sorted(set(sp)); cat = [e for e in els if e not in ANION_R]; an = [e for e in els if e in ANION_R]
    # NEB transition-state version
    ris = per_species_min(f0, sp, k, f0[k], lat)
    rfs = per_species_min(imgs[6][1], sp, k, imgs[6][1][k], lat)
    rts = per_species_min(imgs[t][1], sp, k, imgs[t][1][k], lat)
    rec['dd_TS'] = dd_from(ris, rfs, rts, els)
    rec['dd_TS_cation'] = dd_from(ris, rfs, rts, cat); rec['dd_TS_anion'] = dd_from(ris, rfs, rts, an)
    # minimum distance of the moving ion to any atom in intermediate images (NEB sanity)
    rec['min_dist_mid_A'] = float(min(mic_dist(np.delete(imgs[i][1], k, 0), imgs[i][1][k], lat).min() for i in range(1, 6)))
    # NEB-free linear-path version on the initial-state framework
    path_mins = {e: np.inf for e in els}
    ov = -np.inf
    radius = np.array([R_ION[ion] if e == ion else ANION_R.get(e, PROPS.get(e, {}).get('average_ionic_radius_A') or np.nan)
                       for e in sp])
    keep = np.arange(len(sp)) != k
    s_list = np.linspace(0, 1, NS)
    d0 = d1 = None
    for s in s_list:
        x = xs + s*(xf - xs)
        dist = mic_dist(f0, x, lat); dist[k] = np.inf
        for e in els:
            m = (sp == e) & keep
            if m.any(): path_mins[e] = min(path_mins[e], float(dist[m].min()))
        rr = R_ION[ion] + radius
        o = ((rr - dist)/rr)[keep & np.isfinite(radius)]
        ov = max(ov, float(o.max()))
        if s == 0: d0 = {e: float(dist[(sp == e) & keep].min()) for e in els if ((sp == e) & keep).any()}
        if s == 1: d1 = {e: float(dist[(sp == e) & keep].min()) for e in els if ((sp == e) & keep).any()}
    rec['dd_lin'] = dd_from(d0, d1, path_mins, els)
    rec['dd_lin_cation'] = dd_from(d0, d1, path_mins, cat); rec['dd_lin_anion'] = dd_from(d0, d1, path_mins, an)
    rec['ndd_lin'] = rec['dd_lin']/R_ION[ion]
    rec['overlap_lin'] = ov
    rec['radius_missing'] = int((~np.isfinite(radius)).sum())
    return rec


def build():
    cache = OUT/'paths.csv'
    if cache.exists():
        return pd.read_csv(cache, dtype={'icsd': str})
    ion_of = {}
    for ion in IONS:
        for ic in pd.read_csv(SI/f'S1_{ion}.csv').ICSD.astype(str).unique():
            ion_of.setdefault(ic, []).append(ion)
    e = pd.read_csv(ROOT/'data/external/uma_neb_figshare/UMA_NEB_energy.csv')
    p = e.St_list.str.extract(r'^(\d+)_(\d+)_(\d+)_relax$')
    e['icsd'], e['path'], e['img'] = p[0], p[1].astype(int), p[2].astype(int)
    z = zipfile.ZipFile(ZIP); rows = []
    for (ic, path), g in e.groupby(['icsd', 'path'], sort=False):
        ions = ion_of.get(ic, [])
        if len(ions) != 1:
            rows.append({'icsd': ic, 'path': path, 'error': f'ion sheets: {ions}'}); continue
        try:
            rows.append(path_record(z, ic, path, g.sort_values('img')['UMA-energy'].to_numpy(), ions[0]))
        except Exception as ex:
            rows.append({'icsd': ic, 'path': path, 'ion': ions[0], 'error': repr(ex)})
    d = pd.DataFrame(rows); d.to_csv(cache, index=False)
    return d


def macro_aucpr(low, score):
    return 50*(average_precision_score(low, score) + average_precision_score(1-low, -score))


def boot_idx(g, rng):
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    while True:
        yield np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = build()
    if 'error' not in d: d['error'] = np.nan
    d['excluded'] = d.error.notna()
    d.loc[d.E_KRA > 4, 'excluded'] = True; d.loc[d.hop_A > 7, 'excluded'] = True; d.loc[d.min_dist_mid_A < 0.8, 'excluded'] = True
    summ = {'paths_total': len(d), 'excluded': int(d.excluded.sum()),
            'excluded_by_reason': {'error': int(d.error.notna().sum()),
                                   'E_KRA>4': int((d.E_KRA > 4).sum()), 'hop>7': int((d.hop_A > 7).sum()),
                                   'min_dist<0.8': int((d.min_dist_mid_A < 0.8).sum())}}
    a = d[~d.excluded].reset_index(drop=True)
    summ['paths_used_by_ion'] = a.ion.value_counts().to_dict(); summ['structures_by_ion'] = a.groupby('ion').icsd.nunique().to_dict()
    # V1: our dd_TS vs S1 dd(TS_d),all on structures whose KRA sets agree
    v = []
    for ion in IONS:
        s1 = pd.read_csv(SI/f'S1_{ion}.csv'); s1['icsd'] = s1.ICSD.astype(str)
        for ic, g in s1.groupby('icsd'):
            q = d[(d.icsd == ic) & d.error.isna()]
            if len(q) != len(g) or not np.allclose(np.sort(q.E_KRA), np.sort(g.Ea_KRA), atol=2e-3): continue
            gs, qs = g.sort_values('Ea_KRA'), q.sort_values('E_KRA')
            for (_, r1), (_, r2) in zip(gs.iterrows(), qs.iterrows()):
                v.append({'ion': ion, 'icsd': ic, 'S1_dd': r1['dd(TS_d),all'], 'our_dd_TS': r2.dd_TS, 'S1_E': r1.Ea_KRA, 'our_E': r2.E_KRA})
    V = pd.DataFrame(v); V.to_csv(OUT/'V1_dd_check.csv', index=False)
    summ['V1'] = {ion: {'pairs': int(len(g)), 'pearson': float(np.corrcoef(g.S1_dd, g.our_dd_TS)[0, 1]),
                        'MAE_A': float((g.S1_dd - g.our_dd_TS).abs().mean())} for ion, g in V.groupby('ion')}
    # Q1: per-ion rank and classification
    rows = []
    for ion in IONS:
        z = a[a.ion == ion].reset_index(drop=True); y = z.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int)
        gen = boot_idx(z.icsd.to_numpy(), np.random.default_rng(SEED))
        B = {c: [] for c in DESC}; Bdiff = []
        for _ in range(NB):
            t = next(gen)
            rr = {c: spearmanr(z[c].to_numpy()[t], y[t], nan_policy='omit').statistic for c in DESC}
            for c in DESC: B[c].append(rr[c])
            Bdiff.append(rr['dd_lin'] - rr['dd_TS'])
        for c in DESC:
            m = z[c].notna()
            rows.append({'ion': ion, 'descriptor': c, 'paths': int(m.sum()), 'structures': int(z[m].icsd.nunique()),
                         'low_fraction': float(low[m].mean()),
                         'rho': spearmanr(z.loc[m, c], y[m]).statistic, 'lo95': np.nanquantile(B[c], .025), 'hi95': np.nanquantile(B[c], .975),
                         'macro_AUCPR': macro_aucpr(low[m], -z.loc[m, c].to_numpy())})
        summ.setdefault('Q1_rho_loss_dd_lin_minus_dd_TS', {})[ion] = {
            'diff': float(spearmanr(z.dd_lin, y).statistic - spearmanr(z.dd_TS, y).statistic),
            'lo95': float(np.nanquantile(Bdiff, .025)), 'hi95': float(np.nanquantile(Bdiff, .975))}
    R = pd.DataFrame(rows); R.to_csv(OUT/'per_ion.csv', index=False)
    # Q2/Q3: leave-one-ion-out linear transfer
    T = []
    for c in DESC:
        for ion in IONS:
            tr = a[(a.ion != ion) & a[c].notna()]; te = a[(a.ion == ion) & a[c].notna()]
            b, a0 = np.polyfit(tr[c], tr.E_KRA, 1); bs, as_ = np.polyfit(te[c], te.E_KRA, 1)
            T.append({'descriptor': c, 'held_out': ion, 'transfer_MAE': float(np.abs(te.E_KRA - (a0 + b*te[c])).mean()),
                      'self_fit_MAE': float(np.abs(te.E_KRA - (as_ + bs*te[c])).mean()),
                      'median_baseline_MAE': float(np.abs(te.E_KRA - te.E_KRA.median()).mean()),
                      'slope_transfer': b, 'slope_self': bs})
    T = pd.DataFrame(T); T['transfer_loss'] = T.transfer_MAE - T.self_fit_MAE; T.to_csv(OUT/'transfer.csv', index=False)
    q1 = summ['Q1_rho_loss_dd_lin_minus_dd_TS']
    summ['Q1_NEB_free_retains_info(all ions loss<0.1)'] = bool(all(-v['diff'] < 0.1 for v in q1.values()))
    tl = T.pivot(index='held_out', columns='descriptor', values='transfer_loss')
    summ['Q3_normalisation_improves_transfer(>=3 ions)'] = bool(int((tl['ndd_lin'] < tl['dd_lin']).sum()) >= 3)
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option('display.width', 250)
    print(R.pivot(index='descriptor', columns='ion', values='rho').round(3).to_string())
    print(R.pivot(index='descriptor', columns='ion', values='macro_AUCPR').round(1).to_string())
    print(T.pivot(index='descriptor', columns='held_out', values='transfer_MAE').round(3).to_string())
    print(T.pivot(index='descriptor', columns='held_out', values='self_fit_MAE').round(3).to_string())
    print(T.pivot(index='descriptor', columns='held_out', values='median_baseline_MAE').round(3).iloc[:1].to_string())
    print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__':
    main()
