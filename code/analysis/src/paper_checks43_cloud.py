"""Paper v4.3 check (label-free): UMA paths were computed with periodic images of the 26 neighbouring cells only.
Part 1 (cloudcheck): which paths miss atoms inside the L/2 + 8 A radius. Part 2 (cloudfix): ESB v1.0 with complete images.
Run (project root): experiments/feature_venv/bin/python -W ignore src/paper_checks43_cloud.py
"""
from itertools import product
sys.path.insert(0, '.')
from src.uma_neb_inventory import read_poscar
from src.neighbour23 import UMA_ZIP
import pandas as pd
z = zipfile.ZipFile(UMA_ZIP)
ids = np.load('experiments/components25/grid_uma.npz', allow_pickle=True)['ids']
SH1 = np.array(list(product((-1, 0, 1), repeat=3))); SH3 = np.array(list(product(range(-3, 4), repeat=3)))
bad = []; minmiss = []
for s in ids:
    icsd, path, ion = s.split('|')
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; L = np.linalg.norm(x1 - x0); mid = 0.5*(x0 + x1)
    keep = np.arange(len(sp)) != k; R = 0.5*L + 1.5 + 6.5
    c1 = ((f0[keep][None] + SH1[:, None]).reshape(-1, 3)) @ lat; c3 = ((f0[keep][None] + SH3[:, None]).reshape(-1, 3)) @ lat
    n1 = (np.linalg.norm(c1 - mid, axis=1) <= R).sum(); d3 = np.linalg.norm(c3 - mid, axis=1); n3 = (d3 <= R).sum()
    if n3 != n1:
        # distance from midpoint of the nearest atom missing from the +-1 cloud
        in1 = set(map(tuple, np.round(c1, 6))); miss = [d for c, d in zip(c3, d3) if d <= R and tuple(np.round(c, 6)) not in in1]
        bad.append((s, n1, n3, min(miss), L)); 
print('paths', len(ids), 'with missing atoms', len(bad))
if bad:
    b = pd.DataFrame(bad, columns=['id', 'n1', 'n3', 'nearest_missing_from_mid', 'L'])
    b['gap'] = b.nearest_missing_from_mid - (0.5*b.L + 1.5)   # min distance from any grid point (lower bound)
    print(b.describe()); print(b.sort_values('gap').head(10).to_string())
    b.to_csv('experiments/paper_checks43/uma_cloud_missing.csv', index=False)

# ---- part 2
import sys, zipfile, json, numpy as np, pandas as pd
from itertools import product
from scipy.stats import spearmanr
sys.path.insert(0, '.')
from src.uma_neb_inventory import read_poscar
from src.neighbour23 import UMA_ZIP
from src.surrogate_round15 import ANION_R, CUT, OXI, Q_ION
from src.c2_fast import c2_path
z = zipfile.ZipFile(UMA_ZIP); G = np.load('experiments/components25/grid_uma.npz', allow_pickle=True)
E = G['Ec'][:, 1].astype(float) + 0.1*G['Es'].astype(float); g = E[:, 2:].reshape(len(E), 7, 81); stored = g.min(2).max(1) - (E[:, 0] + E[:, 1])/2
SH3 = np.array(list(product(range(-3, 4), repeat=3))); rows = []
for s, v in zip(G['ids'], stored):
    icsd, path, ion = s.split('|')
    lat, f0, sp, _ = read_poscar(z.read(f'S1_data/{icsd}_{path}_0_relax').decode())
    f6 = read_poscar(z.read(f'S1_data/{icsd}_{path}_6_relax').decode())[1]
    sp = np.array(sp); cand = np.where(sp == ion)[0]
    df = f6 - f0; df -= np.round(df); k = int(cand[np.argmax(np.linalg.norm(df[cand] @ lat, axis=1))])
    x0 = f0[k] @ lat; x1 = (f0[k] + df[k]) @ lat; keep = np.arange(len(sp)) != k
    cart = ((f0[keep][None] + SH3[:, None]).reshape(-1, 3)) @ lat; el = np.tile(sp[keep], len(SH3))
    ox = OXI[icsd]; q = np.array([ox.get(e, 0.0) for e in el]); cat = np.array([e not in ANION_R for e in el])
    full, L = c2_path(cart, el, q, cat, x0, x1, Q_ION[ion], CUT[ion])
    rows.append((icsd, int(path), ion, v, full))
d = pd.DataFrame(rows, columns=['icsd', 'path', 'ion', 'esb_pm1', 'esb_full'])
d.to_csv('experiments/paper_checks43/uma_full_cloud.csv', index=False)
d['diff'] = d.esb_full - d.esb_pm1
print('changed paths', (d['diff'].abs() > 1e-9).sum(), '| max |diff|', d['diff'].abs().max(), '| median |diff| among changed', d.loc[d['diff'].abs() > 1e-9, 'diff'].abs().median())
print('spearman pm1 vs full', spearmanr(d.esb_pm1, d.esb_full).statistic)
