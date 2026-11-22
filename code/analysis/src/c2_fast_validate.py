"""Check fast C2 against the round-15 implementation on the 3179 UMA-NEB paths (pre-registered: Spearman >= 0.98).
Run: experiments/feature_venv/bin/python -W ignore -m src.c2_fast_validate
"""
import json, time, zipfile
from itertools import product
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .common import ROOT
from .uma_neb_inventory import read_poscar
from .c2_fast import c2_path
from .surrogate_round15 import ANION_R, CUT, OXI, Q_ION

ZIP = ROOT/'data/external/uma_neb_figshare/umaneb_data.zip'
SH = np.array(list(product((-1, 0, 1), repeat=3)))


def one(a):
    icsd, path, ion = a
    z = zipfile.ZipFile(ZIP)
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    keep = np.arange(len(sp)) != k
    fw = f0[keep]; el = sp[keep]
    cart = ((fw[None, :, :] + SH[:, None, :]).reshape(-1, 3)) @ lat
    elem = np.tile(el, len(SH)); ox = OXI[icsd]
    q = np.array([ox.get(e, 0.0) for e in elem]); cat = np.array([e not in ANION_R for e in elem])
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat
    c2, L = c2_path(cart, elem, q, cat, x0, x1, Q_ION[ion], CUT[ion])
    return icsd, path, ion, c2


def main():
    F = pd.read_csv(ROOT/'experiments/surrogate15/features.csv', dtype={'icsd': str})
    F = F[F.get('error', pd.Series(index=F.index)).isna()] if 'error' in F else F
    t = time.time()
    with Pool(5) as p: R = p.map(one, [(r.icsd, int(r.path), r.ion) for r in F.itertuples()], chunksize=16)
    R = pd.DataFrame(R, columns=['icsd', 'path', 'ion', 'C2_fast']).merge(F[['icsd', 'path', 'ion', 'C2_r1.5_deq_l0.1']], on=['icsd', 'path', 'ion'])
    R.to_csv(ROOT/'experiments/kahle_c2/c2_fast_validation.csv', index=False)
    rho = spearmanr(R.C2_fast, R['C2_r1.5_deq_l0.1']).statistic
    per = {ion: round(float(spearmanr(g.C2_fast, g['C2_r1.5_deq_l0.1']).statistic), 4) for ion, g in R.groupby('ion')}
    print(f'{len(R)} paths in {time.time()-t:.0f}s ({(time.time()-t)/len(R)*5:.3f} s/path/worker) | Spearman all {rho:.4f} | per ion {per} | PASS (>=0.98): {rho >= 0.98}')


if __name__ == '__main__':
    main()
