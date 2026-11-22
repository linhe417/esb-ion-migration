"""Round 9: four cheap checks (run with experiments/feature_venv/bin/python -m src.round9_checks).

A  bulk/total: does the bulk/total risk tier (src/bulk_total_standard.py) explain error on the 1389-record
   composition panel? (a) add gb_risk + bt label as categorical inputs; (b) drop high-risk unknown records from
   training only and score the remaining records; (c) signed residual of confirmed bulk vs total-like records.
B  split ladder: random record split -> composition groups -> composition+DOI transitive groups (the protocol used
   in every earlier round), on the composition panel and on the structure cohort.
C  occupancy-weighted Li-centred RSF (src/round9_structure_features.py) vs the round-6 RSF on the cleaned cohort.
D  pretrained CHGNet embeddings as a descriptor block, with and without the round-6 controls.

Models, seeds, folds and the group-bootstrap gain metric are those of rounds 6-8. No tuning. Exploratory.
"""
import hashlib
import json
import os
import sys
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(k, '1')
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from .common import ROOT
from .run_feature_benchmarks import FoldPCA, enrich, estimator

OUT = ROOT/'experiments/round9_checks'
PROTO = json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
PANEL = ROOT/'data/processed/feature_study_v1/qualityscreened_rt_development.csv'
BT = ROOT/'data/processed/bulk_total_v1/record_bulk_total.csv'
COHORT = ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv'
PHYS = ROOT/'data/processed/physical_integer_v1/manifest.json'
SEEDS = (17, 42, 2026); MODELS = ['Ridge', 'RF', 'XGBoost']
CONTROLS_STRUCT = ['volume_per_atom_A3', 'Li_density_A3_inv', 'Li_framework_clearance_mean_A', 'r_3D_A']
OCC_SCALARS = ['occ_sites_per_Li', 'occ_partial_site_fraction', 'occ_mean_site_occupancy', 'occ_Li_X_shell_mean_A']


def transform(num, cat, block):
    parts = []
    if num: parts.append(('numeric', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()), num))
    if cat: parts.append(('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat))
    if block: parts.append(('block', make_pipeline(StandardScaler(), FoldPCA()), block))
    return ColumnTransformer(parts, sparse_threshold=0)


def splitter(kind, seed, d):
    if kind == 'random': return KFold(5, shuffle=True, random_state=seed).split(d)
    g = d.composition_id if kind == 'composition' else d.leakage_group_id
    return GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(d, groups=g)


def run(d, y, kind, modes, models, tag, train_mask=None):
    """modes: name -> (num, cat, block, train_filter or None). Returns long prediction table."""
    rows = []
    for seed in SEEDS:
        for fold, (tr, te) in enumerate(splitter(kind, seed, d)):
            if kind == 'group':
                a, b = d.iloc[tr], d.iloc[te]
                if set(a.composition_id) & set(b.composition_id): raise RuntimeError('composition leakage')
            for name in models:
                for mode, (num, cat, block, keep) in modes.items():
                    t = tr if keep is None else tr[keep[tr]]
                    if name == 'median': p = np.full(len(te), np.median(y[t]))
                    else:
                        m = Pipeline([('t', transform(num, cat, block)), ('r', estimator(name, seed+fold, False, PROTO))])
                        m.fit(d.iloc[t], y[t]); p = m.predict(d.iloc[te])
                    rows.extend({'panel': tag, 'split': kind, 'seed': seed, 'fold': fold, 'model': name, 'mode': mode,
                                 'record': d.iloc[i]['_id'], 'group': d.iloc[i]['leakage_group_id'],
                                 'observed': float(y[i]), 'pred': float(v)} for i, v in zip(te, p))
        print(tag, kind, 'seed', seed, 'done', flush=True)
    return pd.DataFrame(rows)


def gains(p, base, modes, ncomp, subset=None, seed=61109):
    out = []
    for model, g in p.groupby('model'):
        z = g.pivot_table(index=['seed', 'record', 'group', 'observed'], columns='mode', values='pred').reset_index()
        if subset is not None: z = z[z.record.isin(subset)]
        for mode in modes:
            v = z.assign(g=abs(z.observed-z[base])-abs(z.observed-z[mode])).groupby('group').g.mean().to_numpy()
            bs = v[np.random.default_rng(seed).integers(0, len(v), size=(5000, len(v)))].mean(1)
            out.append({'model': model, 'mode': mode, 'vs': base, 'groups': len(v), 'records': z.record.nunique(),
                        'group_gain_dex': v.mean(), 'lo95': np.quantile(bs, .025), 'hi95': np.quantile(bs, .975),
                        'widened_lo': np.quantile(bs, .025/ncomp), 'widened_hi': np.quantile(bs, 1-.025/ncomp),
                        'base_group_MAE': z.assign(e=abs(z.observed-z[base])).groupby('group').e.mean().mean()})
    return pd.DataFrame(out)


def mae_table(p):
    p = p.assign(ae=(p.pred-p.observed).abs())
    rec = p.groupby(['panel', 'split', 'model', 'mode']).ae.mean().rename('record_MAE')
    grp = p.groupby(['panel', 'split', 'model', 'mode', 'group']).ae.mean().groupby(['panel', 'split', 'model', 'mode']).mean().rename('group_MAE')
    return pd.concat([rec, grp], axis=1).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = set(sys.argv[1:]) or {'panel', 'cohort'}
    sp = OUT/'summary.json'
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    pd.set_option('display.width', 220)
    with threadpool_limits(limits=1):
      if 'panel' in parts:
        # ---------- composition panel: A + B ----------
        d = enrich(pd.read_csv(PANEL, keep_default_na=False))
        bt = pd.read_csv(BT)[['record_id', 'gb_risk', 'bt_label', 'family_group']]
        d = d.merge(bt, on='record_id', how='left', validate='one_to_one').reset_index(drop=True)
        d['bt_simple'] = d.bt_label.map({'bulk': 'bulk', 'total': 'total_like', 'probable_total': 'total_like',
                                         'bulk_equals_total': 'glass_or_single_crystal'}).fillna('unknown')
        d['_id'] = d.record_id
        y = d.log10_sigma_S_cm.to_numpy(float)
        el = [c for c in d if c.startswith('fraction_')]
        hr = (d.gb_risk.eq('high') & d.bt_label.eq('unknown')).to_numpy()
        modesA = {'composition': (el, [], [], None), 'composition_bt': (el, ['gb_risk', 'bt_simple'], [], None),
                  'train_without_highrisk_unknown': (el, [], [], ~hr)}
        pA = run(d, y, 'group', modesA, ['median']+MODELS, 'panel')
        pB = pd.concat([run(d, y, k, {'composition': (el, [], [], None)}, ['median']+MODELS, 'panel') for k in ['random', 'composition']])
        pA.to_csv(OUT/'panel_group_predictions.csv', index=False); pB.to_csv(OUT/'panel_split_predictions.csv', index=False)
        gA = pd.concat([gains(pA[pA.model != 'median'], 'composition', ['composition_bt'], 3),
                        gains(pA[pA.model != 'median'], 'composition', ['train_without_highrisk_unknown'], 3,
                              subset=set(d.loc[~hr, '_id']))])
        gA.to_csv(OUT/'A_bulk_total_gains.csv', index=False)
        base = pA[pA['mode'] == 'composition'].merge(d[['_id', 'gb_risk', 'bt_simple', 'family_group']], left_on='record', right_on='_id')
        base['err'] = base.pred-base.observed
        tier = base.groupby(['model', 'gb_risk']).agg(records=('record', 'nunique'), MAE=('err', lambda s: s.abs().mean())).reset_index()
        sign = []
        for (model, lab), g in base[base.model != 'median'].groupby(['model', 'bt_simple']):
            v = g.groupby('group').err.mean().to_numpy()
            bs = v[np.random.default_rng(7).integers(0, len(v), size=(5000, len(v)))].mean(1)
            sign.append({'model': model, 'bt_simple': lab, 'records': g.record.nunique(), 'groups': len(v),
                         'mean_signed_err_pred_minus_obs': v.mean(), 'lo95': np.quantile(bs, .025), 'hi95': np.quantile(bs, .975)})
        tier.to_csv(OUT/'A_mae_by_risk.csv', index=False); pd.DataFrame(sign).to_csv(OUT/'A_signed_residual.csv', index=False)
        mB = mae_table(pd.concat([pA, pB])); mB.to_csv(OUT/'mae_panel.csv', index=False)
        summ.update({'panel_records': len(d), 'panel_groups': int(d.leakage_group_id.nunique()),
                     'panel_high_risk_unknown': int(hr.sum())})
        print(mB.round(3).to_string(index=False)); print(gA.round(3).to_string(index=False)); print(tier.round(3).to_string(index=False))
        print(pd.DataFrame(sign).round(3).to_string(index=False))
      if 'cohort' in parts:
        # ---------- structure cohort: B + C + D ----------
        c = pd.read_csv(COHORT); c['name'] = c.name.astype(str)
        occ = pd.read_csv(OUT/'occ_features.csv'); occ['name'] = occ.name.astype(str)
        ch = pd.read_csv(OUT/'chgnet_features.csv'); ch['name'] = ch.name.astype(str)
        c = c.merge(occ, on='name', validate='one_to_one').merge(ch, on='name', validate='one_to_one').reset_index(drop=True)
        c['_id'] = c.name
        yc = c.log_target.to_numpy(float)
        frac = [x for x in c if x.startswith('fraction_')]; controls = frac+CONTROLS_STRUCT
        rsf = [x for x in c if x.startswith('rsf_')]; orsf = [x for x in c if x.startswith('occ_rsf_')]
        chg = [x for x in c if x.startswith('chgnet_crys_') or x.startswith('chgnet_li_')]
        cat = ['chemistry_class']
        modesC = {'controls': (controls, cat, [], None), 'composition_only': (frac, cat, [], None),
                  'rsf_block': (controls, cat, rsf, None), 'occ_rsf_block': (controls, cat, orsf, None),
                  'occ_scalars': (controls+OCC_SCALARS, cat, [], None), 'chgnet_block': (controls, cat, chg, None),
                  'chgnet_alone': ([], cat, chg, None)}
        pC = run(c, yc, 'group', modesC, ['median']+MODELS, 'cohort')
        pCB = pd.concat([run(c, yc, k, {'controls': (controls, cat, [], None)}, ['median']+MODELS, 'cohort') for k in ['random', 'composition']])
        pC.to_csv(OUT/'cohort_group_predictions.csv', index=False); pCB.to_csv(OUT/'cohort_split_predictions.csv', index=False)
        cm = [m for m in modesC if m != 'controls']
        gC = gains(pC[pC.model != 'median'], 'controls', cm, 3*len(cm))
        status = {r['name']: r['status'] for r in json.loads(PHYS.read_text())['records']}
        unrep = set(c.loc[c.name.map(status).eq('not_repairable'), '_id'])
        gU = gains(pC[pC.model != 'median'], 'controls', ['rsf_block', 'occ_rsf_block', 'chgnet_block'], 9, subset=unrep)
        gC.to_csv(OUT/'CD_cohort_gains.csv', index=False); gU.to_csv(OUT/'CD_unrepairable_subset_gains.csv', index=False)
        mC = mae_table(pd.concat([pC, pCB])); mC.to_csv(OUT/'mae_cohort.csv', index=False)
        summ.update({'cohort_records': len(c), 'cohort_groups': int(c.leakage_group_id.nunique()),
                'cohort_unrepairable': len(unrep), 'chgnet_sources': c.chgnet_source.value_counts().to_dict(),
                'occ_rsf_nonLi_identical_to_round6': bool(np.allclose(c[[f'occ_rsf_nonLi_{k}' for k in range(48)]].to_numpy(),
                                                                     c[[f'rsf_nonLi_{k}' for k in range(48)]].to_numpy(), atol=1e-6)),
                'inputs_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [PANEL, BT, COHORT, OUT/'occ_features.csv', OUT/'chgnet_features.csv']}})
        print(mC.round(3).to_string(index=False)); print(gC.round(3).to_string(index=False)); print(gU.round(3).to_string(index=False))
    sp.write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()
