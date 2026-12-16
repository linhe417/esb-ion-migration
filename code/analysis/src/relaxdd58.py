"""Round 58 (post hoc; protocol: code/protocols/relaxdd58/protocol.md): Δd at the relaxed DFT TS on LiTraj.
  python3 code/analysis/src/relaxdd58.py
"""
import json, math, sys, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'code/analysis/src'))
from litraj_io import read_frames, mover  # noqa: E402

ZIP = ROOT/'data/external/litraj/nebDFT2k.zip'
OUT = ROOT/'code/results/relaxdd58'
T20 = ROOT/'code/results/litraj20/analysis_table.csv'
CUTF = next(ROOT.rglob('S5_Li.csv'), None)
NB, SEED = 5000, 61158


def nearest(lat, pos, x, reach=7.0):
    inv = np.linalg.inv(lat); f = (pos - x) @ inv; f -= np.round(f); v = f @ lat
    sp = [abs(np.linalg.det(lat))/np.linalg.norm(np.cross(lat[(a+1) % 3], lat[(a+2) % 3])) for a in range(3)]
    n = [int(math.ceil(reach/s)) for s in sp]
    sh = np.array([(a, b, c) for a in range(-n[0], n[0]+1) for b in range(-n[1], n[1]+1) for c in range(-n[2], n[2]+1)]) @ lat
    return np.linalg.norm(v[None] + sh[:, None], axis=-1).min(0), np.linalg.norm(v[None] + sh[:, None], axis=-1)


def job(args):
    edge, CUT = args
    try:
        z = zipfile.ZipFile(ZIP)
        init = read_frames(z.read(f'nebDFT2k/{edge}_init.xyz').decode())
        rel = read_frames(z.read(f'nebDFT2k/{edge}_relaxed.xyz').decode())
        k, _, _ = mover(init)
        E = np.array([f[3] for f in rel]); t = int(np.argmax(E))
        sp = rel[0][1]; keep = np.arange(len(sp)) != k; el = sp[keep]
        ref = {}
        for img in (rel[0], rel[-1]):
            lat, _, pos, _ = img; _, D = nearest(lat, pos[keep], pos[k])
            for e in set(el):
                c = CUT.get(e)
                if c is None or not np.isfinite(c): continue
                d = D[:, el == e].ravel(); ref.setdefault(e, []).extend(d[d <= c].tolist())
        ref = {e: float(np.mean(v)) for e, v in ref.items() if v}
        lat, _, pos, _ = rel[t]; dmin, _ = nearest(lat, pos[keep], pos[k])
        vals = [ref[e] - dmin[el == e].min() for e in ref]
        return {'edge_id': edge, 'dd_relax': float(max(vals)) if vals else np.nan, 'ts_image_rel': t}
    except Exception as ex:
        return {'edge_id': edge, 'error': repr(ex)}


def main():
    CUT = pd.read_csv(CUTF).set_index('Element')['1st_neigh_cutoff'].to_dict()
    d = pd.read_csv(T20)
    cache = OUT/'features.csv'
    if cache.exists(): F = pd.read_csv(cache)
    else:
        with Pool(4) as p: F = pd.DataFrame(p.map(job, [(e, CUT) for e in d.edge_id], chunksize=8))
        F.to_csv(cache, index=False)
    d = d.merge(F, on='edge_id'); nerr = int(d['error'].notna().sum()) if 'error' in d else 0
    d = d.dropna(subset=['dd_relax']).reset_index(drop=True)
    y = d.em_dft.to_numpy()
    desc = {'ESB': d.ESB, 'dd_relax': d.dd_relax, 'dd_unrelaxed': d.dd_NEB}
    g = d.material_id.to_numpy(); ug = np.unique(g); ix = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(SEED); B = {k: [] for k in desc}
    for _ in range(NB):
        tt = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])
        for kk, v in desc.items(): B[kk].append(spearmanr(v.to_numpy()[tt], y[tt]).statistic)
    B = {kk: np.array(v) for kk, v in B.items()}
    res = {'n': len(d), 'errors': nerr, 'materials': int(len(ug)),
           'rho_dd_relax_vs_unrelaxed': float(spearmanr(d.dd_relax, d.dd_NEB).statistic)}
    for kk, v in desc.items():
        res[kk] = {'rho': float(spearmanr(v, y).statistic), 'ci': [float(x) for x in np.quantile(B[kk], [.025, .975])]}
    for a, b in [('ESB', 'dd_relax'), ('dd_relax', 'dd_unrelaxed')]:
        df = B[a] - B[b]
        res[f'{a}-{b}'] = {'point': res[a]['rho'] - res[b]['rho'], 'ci': [float(x) for x in np.quantile(df, [.025, .975])]}
    (OUT/'results.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
