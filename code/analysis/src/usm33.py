"""Round 33: static ESB screen on the USMNet experimental cohort (physical_integer_v1 ordered supercells, seed s42).
  experiments/dd_venv/bin/python -I -W ignore src/usm33.py compute [workers]
  experiments/dd_venv/bin/python -I -W ignore src/usm33.py evaluate
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor
from sklearn.metrics import average_precision_score, roc_auc_score
from s4_struct_run import c2_structure

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/discover33/usm'; PI = ROOT/'data/processed/physical_integer_v1'
CUT = pd.read_csv(ROOT/'experiments/uma_neb/si_csv/S5_Li.csv').set_index('Element')['1st_neigh_cutoff'].to_dict()
SOFT = {'S', 'Se', 'Te', 'Cl', 'Br', 'I'}; SEED = 63500


def names():
    st = pd.read_csv(PI/'summary/repair_status.csv', dtype={'name': str})
    return st[st.status.isin(['unchanged', 'repaired'])].name.tolist()


def job(name):
    out = OUT/f'{name}.json'
    if out.exists(): return
    t = time.time(); rec = {'name': name}
    try:
        s = AseAtomsAdaptor.get_structure(read(str(PI/'structures'/f'{name}_s42.extxyz')))
        rec.update(c2_structure(s, 'Li', CUT)); rec['n_atoms'] = len(s)
    except Exception as ex: rec['error'] = repr(ex)
    rec['seconds'] = time.time() - t; tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(out)


def compute(w):
    OUT.mkdir(parents=True, exist_ok=True); nm = names(); print('structures', len(nm), flush=True)
    with Pool(w) as p:
        for k, _ in enumerate(p.imap_unordered(job, nm), 1):
            if k % 20 == 0: print(k, time.strftime('%H:%M:%S'), flush=True)


def gboot(fn, grp, B=2000):
    rng = np.random.default_rng(SEED); g = pd.Series(grp); u = g.unique(); idx = {k: np.where(g == k)[0] for k in u}; v = []
    for _ in range(B):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        try: v.append(fn(i))
        except Exception: pass
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def evaluate():
    C = pd.read_csv(ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv', dtype={'name': str})
    R = pd.DataFrame([json.loads(p.read_text()) for p in OUT.glob('*.json')]); R['name'] = R.name.astype(str)
    d = C.merge(R, on='name', how='inner'); d = d[d.log_target.notna()].reset_index(drop=True)
    els = d.composition.str.findall(r'[A-Z][a-z]?').map(set); d['soft'] = els.map(lambda e: float(bool(e & SOFT)))
    big = d.C2_3D.max() + 1; d['esb'] = d.C2_3D.fillna(big)
    d['fast'] = (d.log_target >= -4).astype(int); y = d.fast.to_numpy(); ls = d.log_target.to_numpy()
    rk = lambda v: pd.Series(v).rank(pct=True).to_numpy()
    sp = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))
    def scores(i):
        e = d.esb.to_numpy()[i]; s = d.soft.to_numpy()[i]; return -e, rk(-e) + 0.3*s
    grp = d.leakage_group_id.astype(str).to_numpy(); out = {'n': len(d), 'n_fast': int(y.sum()), 'base rate': float(y.mean()),
           'n_nonpercolating': int(d.C2_3D.isna().sum()), 'errors': int(R.get('error', pd.Series(dtype=object)).notna().sum())}
    a = np.arange(len(d)); e0, s4 = scores(a)
    out['AUC -ESB'] = roc_auc_score(y, e0); out['AUC -ESB 95%'] = gboot(lambda i: roc_auc_score(y[i], scores(i)[0]), grp)
    out['AUC soft only'] = roc_auc_score(y, d.soft); out['AUC S4prime'] = roc_auc_score(y, s4)
    out['AP base'] = float(y.mean()); out['AP -ESB'] = average_precision_score(y, e0); out['AP S4prime'] = average_precision_score(y, s4)
    out['dAP S4prime - ESB 95%'] = gboot(lambda i: average_precision_score(y[i], scores(i)[1]) - average_precision_score(y[i], scores(i)[0]), grp)
    top = lambda s: float(y[np.argsort(-s, kind='stable')[:10]].mean()); out['P@10 -ESB'] = top(e0); out['P@10 S4prime'] = top(s4)
    out['rho(-ESB, logsig)'] = sp(e0, ls); out['rho(-ESB, logsig) 95%'] = gboot(lambda i: sp(scores(i)[0], ls[i]), grp)
    out['rho(S4prime, logsig)'] = sp(s4, ls)
    ea = d['Arrhenius Barrier (eV)'].to_numpy(float); ok = np.isfinite(ea) & d.C2_3D.notna().to_numpy()
    if ok.sum() > 10:
        j = np.where(ok)[0]; out['n with Ea'] = int(ok.sum())
        out['rho(ESB_3D, Ea)'] = sp(d.C2_3D.to_numpy()[j], ea[j])
        out['rho(ESB_3D, Ea) 95%'] = gboot(lambda i: sp(d.C2_3D.to_numpy()[j][i], ea[j][i]), grp[j])
        out['rho(Ec_3D, Ea)'] = sp(d.Ec_3D.to_numpy()[j], ea[j]); out['rho(hop_3D, Ea)'] = sp(d.hop_3D.to_numpy()[j], ea[j])
    within = {}
    for c, x in d.groupby('chemistry_class'):
        if len(x) >= 10: within[c] = {'n': len(x), 'n_fast': int(x.fast.sum()), 'rho(-ESB, logsig)': sp(-x.esb, x.log_target),
                                      'rho(ESB, Ea)': sp(x.C2_3D[x['Arrhenius Barrier (eV)'].notna()], x['Arrhenius Barrier (eV)'].dropna()) if x['Arrhenius Barrier (eV)'].notna().sum() >= 8 else None}
    out['within class'] = within
    d.to_csv(OUT.parent/'usm_validation.csv', index=False); (OUT.parent/'usm_summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'compute': lambda: compute(int(sys.argv[2]) if len(sys.argv) > 2 else 2), 'evaluate': evaluate}[sys.argv[1]]()
