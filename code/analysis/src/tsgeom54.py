"""Round 54: does the ESB path search locate the NEB transition state? (protocols/tsgeom54/protocol.md)

Input : data/external/uma_neb_figshare/{umaneb_data.zip, UMA_NEB_energy.csv} (figshare 10.6084/m9.figshare.32221506)
        code/results/uma_neb/path_barriers.csv (ts_image), code/results/escc_round18/analysis_table.csv (split)
Output: code/results/tsgeom54/{paths.csv, results.json}
Run   : <venv>/bin/python code/analysis/src/tsgeom54.py   (from the repository root)
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Lattice, Structure
from scipy.stats import wilcoxon, spearmanr

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/'code'))
from esb.core import _offsets, NSLICE, RADII, LOCAL, LAM, RHO, c2_path  # noqa: E402
from esb.cutoffs import cutoffs  # noqa: E402
from esb.neb import esb_neb  # noqa: E402
from esb.oxidation import ANIONS, Q_ION, oxidation_dict  # noqa: E402
from esb.structure import _cloud  # noqa: E402
from scipy.special import erfc  # noqa: E402

ZIP = REPO/'data/external/uma_neb_figshare/umaneb_data.zip'
OUT = REPO/'code/results/tsgeom54'
SEED, NBOOT = 54054, 2000


def read_poscar(text):
    ln = text.splitlines()
    scale = float(ln[1].split()[0])
    lat = np.array([[float(x) for x in ln[i].split()[:3]] for i in (2, 3, 4)])*scale
    species, counts = ln[5].split(), [int(x) for x in ln[6].split()]
    cart = ln[7].strip().lower().startswith(('c', 'k'))
    n = sum(counts)
    xyz = np.array([[float(x) for x in ln[8+i].split()[:3]] for i in range(n)])
    frac = np.linalg.solve(lat.T, (xyz*scale).T).T if cart else xyz
    sp = [s for s, c in zip(species, counts) for _ in range(c)]
    return Structure(Lattice(lat), sp, frac)


def esb_path_points(cart, elem, q, cation, x0, x1, q_m, cutoff):
    """Same computation as esb.core.c2_path (v1.0), but also returns the plane minimisers and the ESB value."""
    H = x1 - x0; L = float(np.linalg.norm(H)); u = H/L
    mid = 0.5*(x0 + x1)
    keep = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + RADII[-1] + LOCAL
    c, el, qq, cat = cart[keep], elem[keep], q[keep], cation[keep]
    d0 = np.linalg.norm(c - x0, axis=1); d1 = np.linalg.norm(c - x1, axis=1)
    rref = np.full(len(c), np.nan)
    for e in set(el):
        co = cutoff.get(e)
        if co is None or not np.isfinite(co): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= co], d1[m][d1[m] <= co]])
        if len(v): rref[m] = v.mean()
    ok = np.isfinite(rref)
    off = _offsets(u); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    plane_pts = np.stack([x0 + s*H + off for s in sl])          # (7, 81, 3)
    pts = np.vstack([x0[None], x1[None], plane_pts.reshape(-1, 3)])
    D = np.maximum(np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=-1), 1e-3)
    Ec = q_m*(qq[cat][None, :]*erfc(D[:, cat]/RHO)/D[:, cat]).sum(1)
    Es = (np.clip(rref[ok][None, :] - D[:, ok], 0, None)**2).sum(1)
    E = Ec + LAM*Es
    grid = E[2:].reshape(NSLICE, len(off))
    amin = grid.argmin(1); pmin = grid.min(1); kstar = int(pmin.argmax())
    minimisers = plane_pts[np.arange(NSLICE), amin]
    esb = float(pmin.max() - (E[0] + E[1])/2)
    return esb, minimisers, kstar, sl


def path_geometry(images, ion):
    s0, s6 = images[0], images[6]
    sp = np.array([x.specie.symbol for x in s0]); M = s0.lattice.matrix
    f0 = s0.frac_coords; df = s6.frac_coords - f0; df -= np.round(df)
    cand = np.where(sp == ion)[0]
    k = int(cand[np.argmax(np.linalg.norm(df[cand] @ M, axis=1))])
    x0 = f0[k] @ M
    pos = []
    for im in images:
        d = im.frac_coords[k] - f0[k]; d -= np.round(d)
        pos.append((f0[k] + d) @ M)
    return k, x0, np.array(pos)


def seg_dist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab)/np.dot(ab, ab), 0, 1)
    return float(np.linalg.norm(p - (a + t*ab)))


def poly_dist(p, V):
    return min(seg_dist(p, V[i], V[i+1]) for i in range(len(V) - 1))


def one_path(z, icsd, path, ion, ts_image):
    imgs = [read_poscar(z.read(f'S1_data/{icsd}_{path}_{i}_relax').decode()) for i in range(7)]
    k, x0, pos = path_geometry(imgs, ion)
    x1 = pos[6]
    comp = imgs[0].composition + {ion: 1}
    ox = oxidation_dict(comp)
    fw = imgs[0].copy(); fw.remove_sites([k])
    el = np.array([x.specie.symbol for x in fw]); q = np.array([ox.get(e, 0.0) for e in el])
    cat = np.array([e not in ANIONS for e in el])
    L = float(np.linalg.norm(x1 - x0))
    cloud, _, _, elc, qc, catc = _cloud(fw, el, q, cat, 0.5*L + 1.5 + 6.5 + 1.0)
    esb, mins, kstar, sl = esb_path_points(cloud, elc, qc, catc, x0, x1, Q_ION[ion], cutoffs(ion))
    ref = esb_neb(imgs[0], imgs[6], ion=ion)['esb']
    u = (x1 - x0)/L
    P = np.eye(3) - np.outer(u, u)
    x_esb = mins[kstar]; x_mid = 0.5*(x0 + x1)
    poly = np.vstack([x0, mins, x1])
    row = dict(icsd=icsd, path=path, ion=ion, hop_A=L, esb=esb, esb_check=ref, ts_image=int(ts_image),
               esb_plane=int(kstar) + 1, esb_axial=float(sl[kstar]))
    for i in range(1, 6):
        row[f'dpath_esb_{i}'] = poly_dist(pos[i], poly)
        row[f'dpath_line_{i}'] = seg_dist(pos[i], x0, x1)
    row['dpath_esb'] = np.mean([row[f'dpath_esb_{i}'] for i in range(1, 6)])
    row['dpath_line'] = np.mean([row[f'dpath_line_{i}'] for i in range(1, 6)])
    if 1 <= ts_image <= 5:
        xn = pos[ts_image]
        row.update(h_neb=float(np.linalg.norm(P @ (xn - x0))), neb_axial=float(np.dot(xn - x0, u)/L),
                   e_lat_esb=float(np.linalg.norm(P @ (x_esb - xn))), e_lat_line=float(np.linalg.norm(P @ (xn - x0))),
                   e_tot_esb=float(np.linalg.norm(x_esb - xn)), e_tot_mid=float(np.linalg.norm(x_mid - xn)))
    return row


def boot_median_diff(df, col_ref, col_esb, rng):
    d = (df[col_ref] - df[col_esb]).to_numpy()
    groups = df['icsd'].to_numpy(); ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    meds = []
    for _ in range(NBOOT):
        pick = rng.choice(ug, len(ug), replace=True)
        meds.append(np.median(np.concatenate([d[idx[g]] for g in pick])))
    p = wilcoxon(d, alternative='greater').pvalue if np.any(d != 0) else 1.0
    return dict(n=int(len(d)), median_diff=float(np.median(d)), ci=[float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
                wilcoxon_p_one_sided=float(p), median_ref=float(df[col_ref].median()), median_esb=float(df[col_esb].median()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pb = pd.read_csv(REPO/'code/results/uma_neb/path_barriers.csv', dtype={'icsd': str})
    sp = pd.read_csv(REPO/'code/results/escc_round18/analysis_table.csv', dtype={'icsd': str})[['icsd', 'path', 'ion', 'split']]
    d = sp.merge(pb.drop(columns='ion'), on=['icsd', 'path'], how='inner')  # ion from the split table (2 K paths are labelled O in pb)
    print('paths with split:', len(d), d.split.value_counts().to_dict())
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for n, r in enumerate(d.itertuples()):
            row = one_path(z, r.icsd, r.path, r.ion, r.ts_image); row['split'] = r.split; row['E_kra'] = r.E_kra_eV
            rows.append(row)
            if n % 250 == 0: print(n, flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT/'paths.csv', index=False)
    chk = float(np.nanmax(np.abs(t.esb - t.esb_check)))
    res = {'implementation_check_max_abs_diff': chk, 'implementation_check_pass': chk < 1e-9}
    rng = np.random.default_rng(SEED)
    for split in ['final', 'dev']:
        s = t[t.split == split]; e = s[s.e_lat_esb.notna()]
        R = {'paths': int(len(s)), 'end_image_ts_excluded': int(s.e_lat_esb.isna().sum()), 'eligible': int(len(e))}
        R['G1_lateral_all'] = boot_median_diff(e, 'e_lat_line', 'e_lat_esb', rng)
        R['G2_lateral_h_ge_0.30'] = boot_median_diff(e[e.h_neb >= 0.30], 'e_lat_line', 'e_lat_esb', rng)
        R['G3_path_deviation'] = boot_median_diff(s, 'dpath_line', 'dpath_esb', rng)
        R['desc_total_vs_mid'] = boot_median_diff(e, 'e_tot_mid', 'e_tot_esb', rng)
        R['desc_fraction_within'] = {f'{c}_{th}': float((e[c] <= th).mean()) for c in ['e_lat_esb', 'e_lat_line', 'e_tot_esb', 'e_tot_mid'] for th in (0.25, 0.5)}
        R['desc_per_ion'] = {ion: {'n': int(len(g)), 'median_e_lat_esb': float(g.e_lat_esb.median()), 'median_e_lat_line': float(g.e_lat_line.median()),
                                   'median_e_tot_esb': float(g.e_tot_esb.median()), 'median_e_tot_mid': float(g.e_tot_mid.median()),
                                   'frac_esb_closer_lat': float((g.e_lat_esb < g.e_lat_line).mean())} for ion, g in e.groupby('ion')}
        R['desc_axial_spearman'] = float(spearmanr(e.esb_axial, e.neb_axial).statistic)
        R['desc_frac_h_ge_0.30'] = float((e.h_neb >= 0.30).mean())
        R['desc_median_h_neb'] = float(e.h_neb.median())
        res[split] = R
    if res['final']['G1_lateral_all']['ci'][0] > 0 and res['final']['G2_lateral_h_ge_0.30']['ci'][0] > 0:
        res['verdict_G1_G2'] = 'pass'
    else:
        res['verdict_G1_G2'] = 'not passed'
    res['verdict_G3'] = 'pass' if res['final']['G3_path_deviation']['ci'][0] > 0 else 'not passed'
    (OUT/'results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
