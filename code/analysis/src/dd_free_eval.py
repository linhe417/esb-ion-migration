"""Round 14b step 3 (pre-registered in experiments/coulomb14/protocol.md, section 14b):
map dd_fast hop pairs onto the UMA-NEB paths and compare the authors' NEB-free Δd with Ec_lin.

Run: experiments/feature_venv/bin/python -W ignore -m src.dd_free_eval
Matching uses fractional coordinates (CIF round trips may rotate the Cartesian frame) and allows dd_fast
to have enlarged the cell by an integer factor per axis.
"""
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import ROOT
from .coulomb_round14 import IONS, NB, THR, cv_auc, evaluate, macro_auc
from .uma_neb_inventory import read_poscar

OUT = ROOT/'experiments/dd_free14'
ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
TOL = 0.3
EC = 'Ec_lin_r2_withmob'


def neb_geometry(z, icsd, path, ion):
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    cand = [i for i, s in enumerate(sp) if s == ion]
    df = f6 - f0; df -= np.round(df)
    k = cand[int(np.argmax(np.linalg.norm(df[cand] @ lat, axis=1)))]
    return lat, f0[k] % 1.0, df[k]


def match(rec, lat_neb, is_frac, hop_frac):
    M = np.array(rec['lattice']); reps = np.rint(np.linalg.norm(M, axis=1)/np.linalg.norm(lat_neb, axis=1)).astype(int)
    reps = np.maximum(reps, 1)
    pf = np.array(rec['pair_frac'])                         # (n_pairs, 2, 3) in dd_fast frame
    s, e = pf[:, 0, :], pf[:, 1, :]
    hop_dd = hop_frac/reps
    best = None
    for shift in np.ndindex(*reps):
        is_dd = (is_frac + np.array(shift))/reps
        for start, vec in ((is_dd, hop_dd), ((is_dd + hop_dd), -hop_dd)):
            d0 = s - start; d0 -= np.round(d0)
            ok0 = np.linalg.norm(d0 @ M, axis=1) < TOL
            dv = (e - s) - vec
            ok1 = np.linalg.norm(dv @ M, axis=1) < TOL
            hit = np.where(ok0 & ok1)[0]
            if len(hit):
                best = int(hit[0]); break
        if best is not None: break
    if best is None: return None
    u = rec['pair_to_unique'][best]
    return rec['path_dd'][u], rec['path_dd_cation'][u], rec['path_dd_anion'][u]


def main():
    P = pd.read_csv(ROOT/'experiments/transfer_desc/paths.csv', dtype={'icsd': str})
    if 'error' not in P: P['error'] = np.nan
    P = P[P.error.isna() & ~(P.min_dist_mid_A < 0.8)]
    F = pd.read_csv(ROOT/'experiments/coulomb14/features.csv', dtype={'icsd': str})
    z = zipfile.ZipFile(ZIP); rows = []; recs = {}
    for r in P.itertuples():
        if r.icsd not in recs:
            p = OUT/'json'/f'{r.icsd}.json'
            recs[r.icsd] = json.loads(p.read_text()) if p.exists() else {'status': 'missing'}
        rec = recs[r.icsd]
        out = {'icsd': r.icsd, 'path': int(r.path), 'ion': r.ion}
        if rec.get('status') != 'ok':
            out['map_status'] = rec.get('status'); rows.append(out); continue
        lat, isf, hop = neb_geometry(z, r.icsd, int(r.path), r.ion)
        m = match(rec, lat, isf, hop)
        if m is None:
            out['map_status'] = 'unmatched'
        else:
            out.update(map_status='ok', dd_free=m[0], dd_free_cation=m[1], dd_free_anion=m[2])
        rows.append(out)
    Mp = pd.DataFrame(rows); Mp.to_csv(OUT/'mapping.csv', index=False)
    d = P[['icsd', 'path', 'ion', 'E_KRA', 'hop_A']].merge(Mp, on=['icsd', 'path', 'ion']).merge(
        F[['icsd', 'path', 'ion', 'dd_lin', EC]], on=['icsd', 'path', 'ion'])
    pairs = pd.read_csv(ROOT/'experiments/transfer_desc/E1_matched_pairs.csv', dtype={'icsd': str})
    disc = set(zip(pairs.ion, pairs.icsd)); d['set'] = ['discovery' if (i, s) in disc else 'confirmation' for i, s in zip(d.ion, d.icsd)]
    summ = {'paths': len(d), 'map_status': d.map_status.value_counts(dropna=False).to_dict(),
            'matched_by_ion': d[d.map_status == 'ok'].groupby('ion').size().to_dict(),
            'dd_fast_errors': [k for k, v in recs.items() if v.get('status') != 'ok']}
    ok = d[d.map_status == 'ok'].copy()
    summ['rho_dd_free_vs_dd_lin'] = {ion: float(spearmanr(g.dd_free, g.dd_lin).statistic) for ion, g in ok.groupby('ion')}
    res = []
    rng = np.random.default_rng(61119)
    for st in ['confirmation', 'discovery']:
        for ion in IONS:
            g = ok[(ok.set == st) & (ok.ion == ion)].dropna(subset=['dd_free', EC]).reset_index(drop=True)
            if g.icsd.nunique() < 5: continue
            r = {'set': st, 'ion': ion, **evaluate(g, ion, 'dd_free', EC)}
            y = g.E_KRA.to_numpy(); low = (y < THR[ion]).astype(int); gg = g.icsd.to_numpy()
            r['AUC_raw_dd_free'] = macro_auc(low, -g.dd_free.to_numpy()); r['AUC_raw_Ec'] = macro_auc(low, -g[EC].to_numpy())
            r['AUC_cv_Ec_alone'] = cv_auc(g[[EC]].to_numpy(float), low, gg)
            ug = np.unique(gg); idx = {u: np.where(gg == u)[0] for u in ug}; diff = []
            for _ in range(NB):
                t = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
                diff.append(spearmanr(g[EC].to_numpy()[t], y[t]).statistic - spearmanr(g.dd_free.to_numpy()[t], y[t]).statistic)
            r['rho_diff_Ec_minus_ddfree'] = float(np.mean(diff)); r['rho_diff_lo95'], r['rho_diff_hi95'] = np.quantile(diff, [.025, .975])
            res.append(r)
    R = pd.DataFrame(res); R.to_csv(OUT/'results.csv', index=False)
    c = R[R.set == 'confirmation']
    nok = int(((c.lo95 > 0) & (c.AUC_gain >= 2)).sum())
    summ['PASS_14b(>=3 ions: partial lo95>0 and AUC gain>=2 over dd_free)'] = {'ions_ok': nok, 'pass': bool(nok >= 3)}
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1, default=str))
    pd.set_option('display.width', 260)
    print(json.dumps(summ, indent=1, default=str))
    cols = ['set', 'ion', 'paths', 'structures', 'rho_dd', 'rho_ec', 'rho_diff_lo95', 'rho_diff_hi95', 'partial', 'lo95', 'hi95',
            'AUC_raw_dd_free', 'AUC_raw_Ec', 'AUC_dd', 'AUC_cv_Ec_alone', 'AUC_dd+ec', 'AUC_gain']
    print(R[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
