"""Post-selection falsification: genuinely held-out domains and cohort-selection sensitivity.

Previously exposed development data only. No external or causal confirmation is claimed.
"""
import hashlib
import json
import os
import time
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT
from .failure_round3 import BASEMODELS, REGIME, control_features, provenance_features
from .run_feature_benchmarks import assert_split, enrich, estimator, preprocess

OUT = ROOT / 'experiments/failure_round3/verification_v1'


def prepare():
    master = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', keep_default_na=False)
    legacy = pd.read_csv(ROOT/'data/processed/feature_study_v1/qualityscreened_rt_development.csv', keep_default_na=False)
    quarantine = pd.read_csv(ROOT/'data/processed/feature_study_v1/known_issue_quarantine.csv')
    expanded = master[master.eligible_primary_clean_numeric & master.reported_rt &
                      ~master.record_id.isin(quarantine.record_id)].copy()
    panels = {}
    audit = []
    for name, raw in [('legacy', legacy), ('all_reported_RT_including_known_extrapolations', expanded)]:
        d = enrich(raw).reset_index(drop=True)
        d['log10_sigma_S_cm'] = pd.to_numeric(d.log10_sigma_S_cm, errors='raise')
        f = provenance_features(d[['record_id', 'composition_id', 'doi_normalized']],
            master[['record_id', 'composition_id', 'doi_normalized', 'lowest_extrapolation_temperature_K']])
        d = d.merge(f, on='record_id', validate='one_to_one')
        d['T_known'] = pd.to_numeric(d.measurement_temperature_K, errors='coerce').notna().astype(float)
        d['T_offset'] = pd.to_numeric(d.measurement_temperature_K, errors='coerce').fillna(298.15)-298.15
        panels[name] = d
        for source, q in d.groupby('dataset'):
            audit.append({'cohort': name, 'dataset': source, 'records': len(q),
                'groups': q.leakage_group_id.nunique(),
                'high_T_evidence_records': int(q.same_comp_DOI_highT_source_evidence.sum()),
                'explicit_source_extrapolation_records': int(q.measurement_method_status.eq('rt_extrapolated_from_higher_T').sum())})
    pd.DataFrame(audit).to_csv(OUT/'cohort_selection_audit.csv', index=False)
    return panels


def domain_split(d, column, value):
    test = d[column].eq(value)
    held_groups = set(d.loc[test, 'leakage_group_id'])
    train = ~d.leakage_group_id.isin(held_groups)
    return np.flatnonzero(train), np.flatnonzero(test)


def save_outer_audit(d, tr, te, stem, tasknum, panel, domain, seed, fold):
    members = []
    for role, indices in [('train', tr), ('test', te)]:
        members.extend({'record_id': d.iloc[i].record_id, 'role': role,
            'composition_id': d.iloc[i].composition_id, 'doi_normalized': d.iloc[i].doi_normalized,
            'leakage_group_id': d.iloc[i].leakage_group_id} for i in indices)
    pd.DataFrame(members).to_csv(OUT/(stem+'_membership.csv'), index=False)
    training = d.iloc[tr]
    return {'task': tasknum, 'cohort': panel, 'domain': domain, 'seed': seed, 'fold': fold,
        'train_records': len(tr), 'test_records': len(te),
        'train_groups': training.leakage_group_id.nunique(), 'test_groups': d.iloc[te].leakage_group_id.nunique(),
        'train_flagged': int(training.same_comp_DOI_highT_source_evidence.sum()),
        'test_flagged': int(d.iloc[te].same_comp_DOI_highT_source_evidence.sum()),
        'composition_overlap': 0, 'DOI_overlap': 0,
        'train_target_min': float(training.log10_sigma_S_cm.min()),
        'train_target_max': float(training.log10_sigma_S_cm.max())}


def expanded_sensitivities(pred):
    """Posthoc scoring subsets only; never feed observed-target strata into a predictor."""
    q = pred[pred.domain.eq('group_CV')]
    p = q.pivot(index=['seed', 'record_id', 'leakage_group_id', 'observed', 'source_flag'],
                columns='mode', values='prediction').reset_index()
    rows = []
    for subset, z in [('all', p), ('observed_gt_minus12', p[p.observed.gt(-12)]),
                      ('observed_gt_minus10', p[p.observed.gt(-10)]),
                      ('observed_gt_minus8', p[p.observed.gt(-8)])]:
        for base, plus in [('controls', 'full_provenance'), ('flag_only', 'full_provenance')]:
            g = z.assign(gain=abs(z.observed-z[base])-abs(z.observed-z[plus])).groupby('leakage_group_id').gain.mean().to_numpy()
            rng = np.random.default_rng(6110626)
            bs = g[rng.integers(0, len(g), size=(5000, len(g)))].mean(1)
            rows.append({'subset': subset, 'base': base, 'plus': plus,
                'records': z.record_id.nunique(), 'groups': len(g), 'group_gain_dex': g.mean(),
                'conditional_lo95': np.quantile(bs, .025), 'conditional_hi95': np.quantile(bs, .975)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {'status': 'post-selection internal falsification; all labels previously exposed; not external confirmation',
        'seeds': [17, 42, 2026], 'inner_group_folds': 3, 'expanded_outer_group_folds': 5,
        'domains': {'chemistry_class': ['oxide / oxyanion', 'sulfide / thioanion'],
                    'dataset': ['obelix', 'liion', 'mchaffie']},
        'domain_purge': 'exclude every training record in any held-out test composition+DOI transitive group',
        'cohort_sensitivity': 'include all clean reported RT labels, including 133 known Caltech high-T extrapolations previously excluded',
        'modes': ['controls', 'flag_only', 'full_provenance'],
        'model_parameters': 'unchanged round3 base models and HistGB residual learner; no tuning',
        'metadata_scope': 'full-source identifier/Tmin metadata available, no conductivity in provenance features',
        'source_selection_sha256': hashlib.sha256((ROOT/'src/unify_datasets.py').read_bytes()).hexdigest(),
        'uncertainty': 'conditional group bootstrap, not adjusted for earlier hypothesis selection or full model refitting'}
    path = OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Protocol changed; use a new output directory')
    if not path.exists(): path.write_text(json.dumps(protocol, indent=2))
    panels = prepare()
    base_protocol = json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    tasks = []
    for seed in protocol['seeds']:
        for column, values in protocol['domains'].items():
            for value in values:
                d = panels['legacy']
                tr, te = domain_split(d, column, value)
                tasks.append(('legacy', column+':'+value, seed, 0, tr, te))
        name = 'all_reported_RT_including_known_extrapolations'
        d = panels[name]
        for fold, (tr, te) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(d, groups=d.leakage_group_id)):
            tasks.append((name, 'group_CV', seed, fold, tr, te))
    predictions = []
    audits = []
    started = time.monotonic()
    with threadpool_limits(limits=1):
        for tasknum, (panel, domain, seed, fold, tr, te) in enumerate(tasks):
            d = panels[panel]
            assert_split(d, tr, te)
            stem = f'task{tasknum:02d}'
            audit = save_outer_audit(d, tr, te, stem, tasknum, panel, domain, seed, fold)
            cached = OUT/(stem+'_predictions.csv')
            if cached.exists() and (OUT/(stem+'_inner_membership.csv')).exists():
                cp = pd.read_csv(cached)
                if (len(cp) == 3*len(te) and cp.groupby(['mode', 'record_id']).size().eq(1).all()
                        and set(cp['mode']) == {'controls', 'flag_only', 'full_provenance'}
                        and set(cp.record_id) == set(d.iloc[te].record_id)
                        and cp.prediction.notna().all()):
                    np.testing.assert_allclose(cp.observed, cp.record_id.map(d.set_index('record_id').log10_sigma_S_cm), rtol=1e-12)
                    inner_cache = pd.read_csv(OUT/(stem+'_inner_membership.csv'))
                    if len(inner_cache) != 3*len(tr):
                        raise ValueError('Incomplete inner membership cache')
                    predictions.extend(cp.to_dict('records'))
                    audits.append(audit)
                    print(stem, 'complete cached predictions verified', flush=True)
                    continue
            numeric = [c for c in d if c.startswith('fraction_')]
            controls = numeric+['p_Ridge', 'p_RF', 'p_XGBoost', 'p_median', 'p_std', 'nearest_L1',
                               'unseen_element_fraction', 'pred_minus_train_median', 'T_known', 'T_offset']
            cats = ['dataset', 'chemistry_class']
            training = d.iloc[tr].reset_index(drop=True)
            parts = []
            membership = []
            for inner, (it, iv) in enumerate(GroupKFold(n_splits=3, shuffle=True, random_state=seed+100+fold).split(training, groups=training.leakage_group_id)):
                assert_split(training, it, iv)
                pp = []
                for modelname in BASEMODELS:
                    model = Pipeline([('transform', preprocess(numeric, [], [])),
                        ('regressor', estimator(modelname, seed+1000+fold*3+inner, False, base_protocol))])
                    model.fit(training.iloc[it], training.iloc[it].log10_sigma_S_cm.astype(float))
                    pp.append(model.predict(training.iloc[iv]))
                pp = np.column_stack(pp)
                f = control_features(training, it, iv, pp, numeric)
                f['residual_target'] = training.iloc[iv].log10_sigma_S_cm.to_numpy(float)-np.median(pp, axis=1)
                parts.append(f)
                for role, indices in [('inner_train', it), ('inner_validation', iv)]:
                    membership.extend({'record_id': training.iloc[i].record_id, 'inner_fold': inner,
                        'role': role, 'leakage_group_id': training.iloc[i].leakage_group_id} for i in indices)
            trainf = pd.concat(parts, ignore_index=True)
            pp = []
            for modelname in BASEMODELS:
                model = Pipeline([('transform', preprocess(numeric, [], [])),
                    ('regressor', estimator(modelname, seed+fold, False, base_protocol))])
                model.fit(d.iloc[tr], d.iloc[tr].log10_sigma_S_cm.astype(float))
                pp.append(model.predict(d.iloc[te]))
            pp = np.column_stack(pp)
            testf = control_features(d, tr, te, pp, numeric)
            local = []
            for mode, columns in [('controls', controls), ('flag_only', controls+[REGIME[0]]),
                                  ('full_provenance', controls+REGIME)]:
                model = Pipeline([('transform', preprocess(columns, cats, [])),
                    ('regressor', HistGradientBoostingRegressor(loss='absolute_error', max_iter=80,
                        max_depth=3, max_leaf_nodes=7, min_samples_leaf=25, l2_regularization=10,
                        learning_rate=.05, early_stopping=False, random_state=seed+fold))])
                model.fit(trainf, trainf.residual_target)
                pred = np.median(pp, axis=1)+model.predict(testf)
                for j, i in enumerate(te):
                    r = d.iloc[i]
                    local.append({'task': tasknum, 'cohort': panel, 'domain': domain, 'seed': seed, 'fold': fold,
                        'mode': mode, 'record_id': r.record_id, 'composition_id': r.composition_id,
                        'leakage_group_id': r.leakage_group_id, 'observed': float(r.log10_sigma_S_cm),
                        'prediction': float(pred[j]), 'source_flag': float(r.same_comp_DOI_highT_source_evidence)})
            predictions.extend(local)
            pd.DataFrame(local).to_csv(OUT/(stem+'_predictions.csv'), index=False)
            pd.DataFrame(membership).to_csv(OUT/(stem+'_inner_membership.csv'), index=False)
            audits.append(audit)
            print(stem, domain, seed, 'train', len(tr), 'test', len(te), flush=True)
    pred = pd.DataFrame(predictions)
    pred.to_csv(OUT/'predictions.csv', index=False)
    pd.DataFrame(audits).to_csv(OUT/'split_audit.csv', index=False)
    p = pred.pivot(index=['cohort', 'domain', 'seed', 'record_id', 'leakage_group_id', 'observed', 'source_flag'],
                   columns='mode', values='prediction').reset_index()
    metrics = []
    for (cohort, domain), q in p.groupby(['cohort', 'domain']):
        for mode in ['flag_only', 'full_provenance']:
            for subset, z in [('all', q), ('flagged', q[q.source_flag.eq(1)]), ('unflagged', q[q.source_flag.eq(0)])]:
                if not len(z): continue
                g = z.assign(base_error=abs(z.observed-z.controls), plus_error=abs(z.observed-z[mode]))
                grouped = g.groupby('leakage_group_id')[['base_error', 'plus_error']].mean()
                gain = (grouped.base_error-grouped.plus_error).to_numpy()
                rng = np.random.default_rng(6110626)
                bs = gain[rng.integers(0, len(gain), size=(5000, len(gain)))].mean(axis=1)
                metrics.append({'cohort': cohort, 'domain': domain, 'mode': mode, 'subset': subset,
                    'records': z.record_id.nunique(), 'groups': len(gain),
                    'control_group_MAE_dex': grouped.base_error.mean(), 'plus_group_MAE_dex': grouped.plus_error.mean(),
                    'group_gain_dex': gain.mean(), 'conditional_lo95': np.quantile(bs, .025),
                    'conditional_hi95': np.quantile(bs, .975)})
    met = pd.DataFrame(metrics)
    met.to_csv(OUT/'metrics.csv', index=False)
    expanded_sensitivities(pred).to_csv(OUT/'expanded_cohort_sensitivity.csv', index=False)
    (OUT/'run_summary.json').write_text(json.dumps({'completed': True, 'tasks': len(tasks),
        'base_fits': 12*len(tasks), 'residual_fits': 3*len(tasks),
        'wall_seconds_last_invocation': time.monotonic()-started, 'external_confirmation': False,
        'execution_note': 'Complete per-task predictions may be resumed; fit counts describe the entire completed experiment.',
        'predictions_sha256': hashlib.sha256((OUT/'predictions.csv').read_bytes()).hexdigest()}, indent=2))
    print(met[(met['mode']=='full_provenance') & (met.subset=='all')].to_string(index=False))


if __name__ == '__main__': main()
