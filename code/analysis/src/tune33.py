"""Round 33: can the static screen be made more accurate? Nested/repeated CV on the 118 validation formulas.
  experiments/dd_venv/bin/python -W ignore -m src.tune33
"""
import csv, io, json, sys, zipfile
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from .common import ROOT
from . import screen21_eval as S21
sys.path.insert(0, str(ROOT/'src')); import dd_fast  # noqa

OUT = ROOT/'experiments/discover33'; CIF = ROOT/'experiments/screen21/cif'
SOFT = {'S', 'Se', 'Te', 'Cl', 'Br', 'I'}; ANI = {'O', 'S', 'Se', 'Te', 'F', 'Cl', 'Br', 'I', 'N'}
SEED, REPS = 63400, 50
WS = [0, 0.1, 0.2, 0.3, 0.5]; CS = [0.03, 0.1, 0.3, 1, 3]
QS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5]; BS = [0.4, 0.5, 0.6, 0.7, 0.8]


def struct_feats(mid):
    s = Structure.from_file(str(CIF/f'{mid}.cif')); el = [x.specie.symbol for x in s]; ox = dd_fast._oxidation_dict_fast(s.composition)
    e = set(el); nli = el.count('Li')
    return {'li_frac': nli/len(s), 'li_dens': nli/s.volume, 'vol_atom': s.volume/len(s),
            'max_cat_ox': max([ox.get(x, 0) for x in e if x not in ANI] or [0]),
            'an_O': float('O' in e), 'an_chal': float(bool(e & {'S', 'Se', 'Te'})), 'an_hal': float(bool(e & {'F', 'Cl', 'Br', 'I'})),
            'an_N': float('N' in e), 'soft': float(bool(e & SOFT))}


def table():
    V = pd.read_csv(OUT/'static_validation.csv')
    d = S21.load()[['material_id', 'C2_3D', 'Ec_3D', 'hop_3D']]
    z = zipfile.ZipFile(ROOT/'data/external/litraj/BVEL13k.zip')
    bv = pd.DataFrame(list(csv.DictReader(io.StringIO(z.read('BVEL13k/BVEL13k_index.csv').decode()))))
    for c in ['E_1D', 'E_2D', 'E_3D']: bv[c] = pd.to_numeric(bv[c], errors='coerce')
    d = d.merge(bv[['material_id', 'E_1D', 'E_2D', 'E_3D']], on='material_id', how='left')
    rows = []
    for r in V.itertuples():
        mids = r.mids.split(','); x = d[d.material_id.isin(mids)]
        f = pd.DataFrame([struct_feats(m) for m in mids]).median()
        rows.append({'red': r.red, 'logsig': r.logsig, 'ESB_3D': x.C2_3D.median(), 'Ec_3D': x.Ec_3D.median(), 'hop_3D': x.hop_3D.median(),
                     'E_1D': x.E_1D.median(), 'E_2D': x.E_2D.median(), 'E_3D': x.E_3D.median(), **f.to_dict()})
    T = pd.DataFrame(rows); T['nonperc'] = T.ESB_3D.isna().astype(float)
    for c in ['ESB_3D', 'Ec_3D', 'hop_3D']: T[c] = T[c].fillna(T[c].max())
    for c in ['E_1D', 'E_2D', 'E_3D']: T[c] = T[c].clip(upper=3.0).fillna(3.0)
    return T


FEATS = ['ESB_3D', 'Ec_3D', 'hop_3D', 'nonperc', 'E_1D', 'E_2D', 'E_3D', 'li_frac', 'li_dens', 'vol_atom', 'an_O', 'an_chal', 'an_hal', 'an_N', 'max_cat_ox']
pr = lambda v: pd.Series(v).rank(pct=True).to_numpy()


def s3(T): return (pr(-T.ESB_3D.to_numpy()) + pr(-T.E_3D.to_numpy()))/2


def p_at(score, y, k=10):
    top = np.argsort(-score, kind='stable')[:k]; return float(y[top].mean()), float(y[top].sum()/max(y.sum(), 1))


def fit_logit(X, y, C):
    sc = StandardScaler().fit(X); m = LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(sc.transform(X), y); return sc, m


def run(T, y):
    n = len(T); X = T[FEATS].to_numpy(float)
    fixed = {'S1 -ESB': -T.ESB_3D.to_numpy(), 'S2 -BVSE': -T.E_3D.to_numpy(), 'S3 rank-avg': s3(T)}
    res = {k: {'AP': average_precision_score(y, v), 'AUC': roc_auc_score(y, v), 'P@10,R@10': p_at(v, y)} for k, v in fixed.items()}
    per = {'S4': [], 'S5': [], 'S6': []}; ap3 = average_precision_score(y, fixed['S3 rank-avg'])
    choices = {'S4 w': [], 'S5 C': [], 'S6 q,b': []}
    for rep in range(REPS):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        o4, o5, o6 = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        for tr, te in skf.split(X, y):
            Tt, yt = T.iloc[tr], y[tr]
            # S4: rank-avg computed on the full set is label-free; w tuned on train folds
            base = s3(T); soft = T.soft.to_numpy()
            w = max(WS, key=lambda w: average_precision_score(yt, (base + w*soft)[tr])); o4[te] = (base + w*soft)[te]; choices['S4 w'].append(w)
            # S5: inner 3-fold CV for C
            inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
            def cvap(C):
                s = np.zeros(len(tr))
                for a, b in inner.split(X[tr], yt):
                    sc, m = fit_logit(X[tr][a], yt[a], C); s[b] = m.decision_function(sc.transform(X[tr][b]))
                return average_precision_score(yt, s)
            C = max(CS, key=cvap); sc, m = fit_logit(X[tr], yt, C); o5[te] = m.decision_function(sc.transform(X[te])); choices['S5 C'].append(C)
            # S6: threshold rule, F1 on train
            er = pr(T.ESB_3D.to_numpy()); bvv = T.E_3D.to_numpy()
            def f1(q, b):
                sel = (er[tr] <= q) & (bvv[tr] < b); tp = (sel & (yt == 1)).sum()
                return 0 if tp == 0 else 2*tp/(sel.sum() + yt.sum())
            q, b = max(((q, b) for q in QS for b in BS), key=lambda t: f1(*t)); o6[te] = (er[te] <= q) & (bvv[te] < b); choices['S6 q,b'].append(f'{q},{b}')
        per['S4'].append({'AP': average_precision_score(y, o4), 'AUC': roc_auc_score(y, o4), 'P@10': p_at(o4, y)[0]})
        per['S5'].append({'AP': average_precision_score(y, o5), 'AUC': roc_auc_score(y, o5), 'P@10': p_at(o5, y)[0]})
        tp = int((o6 & (y == 1)).sum()); per['S6'].append({'precision': tp/max(o6.sum(), 1), 'recall': tp/y.sum(), 'n_sel': int(o6.sum())})
    for k in ['S4', 'S5']:
        P = pd.DataFrame(per[k]); dap = P.AP - ap3
        res[k + (' rank-avg + soft-anion' if k == 'S4' else ' logistic')] = {'AP mean': P.AP.mean(), 'AP 2.5-97.5 over reps': [P.AP.quantile(.025), P.AP.quantile(.975)],
            'AUC mean': P.AUC.mean(), 'P@10 mean': P['P@10'].mean(), 'dAP vs S3 mean': dap.mean(), 'share reps better than S3': float((dap > 0).mean()),
            'tuned better (mean>0 & share>=0.8)': bool(dap.mean() > 0 and (dap > 0).mean() >= 0.8)}
    P6 = pd.DataFrame(per['S6'])
    res['S6 tuned thresholds'] = {'precision mean': P6.precision.mean(), 'recall mean': P6.recall.mean(), 'n_selected mean': P6.n_sel.mean()}
    res['chosen params (counts)'] = {k: pd.Series(v).value_counts().head(4).to_dict() for k, v in choices.items()}
    return res


def main():
    T = table(); T.to_csv(OUT/'tune_table.csv', index=False)
    out = {}
    for name, thr in [('fast = sigma >= 1e-4 (primary)', -4), ('sensitivity: sigma >= 1e-5', -5)]:
        y = (T.logsig >= thr).to_numpy().astype(int); r = run(T, y); r['n_pos'] = int(y.sum()); r['base rate'] = float(y.mean()); out[name] = r
    sc, m = fit_logit(T[FEATS].to_numpy(float), (T.logsig >= -4).to_numpy().astype(int), 0.3)
    out['logistic coefficients (full data, C=0.3, standardized; descriptive only)'] = dict(sorted(zip(FEATS, m.coef_[0].round(3)), key=lambda t: -abs(t[1])))
    (OUT/'tune_summary.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
