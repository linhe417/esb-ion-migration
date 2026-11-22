"""Freeze composition-only predictions before retrieving the new paper's numeric conductivity.

The published abstract already identifies a successful candidate: selection is not blind.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from .common import ROOT, composition, composition_key, chemistry
from .factor_mining import build_factors
from .run_feature_benchmarks import estimator, preprocess


def main():
    out = ROOT/'experiments/prospective_cases/usmnet_20261008'
    out.mkdir(parents=True, exist_ok=True)
    lock = out/'prediction_lock.json'
    if lock.exists():
        print('Existing prediction lock retained:', lock)
        return
    formula, doi = 'Li16ZnSiP2S16', '10.1002/smll.75978'
    master = pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv', keep_default_na=False)
    key = composition_key(formula)
    if master.composition_key.eq(key).any() or master.doi_normalized.str.contains(doi, regex=False).any():
        raise ValueError('Previously exposed master already contains this composition or DOI')
    # The additional exposure list records papers reviewed outside the core master.
    exposure = ROOT/'data/processed/feature_study_v1/previously_reviewed_DOIs.csv'
    if exposure.exists() and doi in set(pd.read_csv(exposure).doi.str.lower()):
        raise ValueError('DOI already in additional exposure registry')
    source = ROOT/'data/processed/feature_study_v1/qualityscreened_rt_development.csv'
    data = pd.read_csv(source, keep_default_na=False)
    evidence = pd.read_csv(ROOT/'experiments/failure_round3/source_evidence_links.csv')
    flagged = set(evidence.loc[evidence.same_comp_DOI_highT_source_evidence.eq(1), 'record_id'])
    query = pd.DataFrame([{'record_id': 'prospective:usmnet_Li16ZnSiP2S16', 'dataset': 'external_pending',
        'stoichiometry_json': json.dumps(composition(formula)), 'formula_raw': formula}])
    q = build_factors(query)
    predictions = []
    protocol = json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    with threadpool_limits(limits=1):
        for panel, d in [('legacy_1389', data), ('no_linked_highT_evidence_1342', data[~data.record_id.isin(flagged)])]:
            f = build_factors(d)
            columns = [c for c in f if c.startswith('fraction_')]
            nearest = NearestNeighbors(n_neighbors=5, metric='manhattan').fit(f[columns])
            distances, indices = nearest.kneighbors(q[columns])
            for seed in [17,42,2026]:
                for name in ['Ridge', 'RF', 'XGBoost']:
                    model = Pipeline([('transform', preprocess(columns, [], [])),
                        ('regressor', estimator(name, seed, False, protocol))])
                    model.fit(f, d.log10_sigma_S_cm.to_numpy(float))
                    value = float(model.predict(q)[0])
                    predictions.append({'training_panel': panel, 'seed': seed, 'model': name,
                        'log10_sigma_prediction': value, 'sigma_prediction_S_cm': 10**value,
                        'training_records': len(d), 'training_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                        'nearest_compositions': [str(d.iloc[i].formula_raw) for i in indices[0]],
                        'nearest_composition_L1_distances': distances[0].tolist()})
    record = {'created_UTC': datetime.now(timezone.utc).isoformat(), 'formula': formula, 'doi': doi,
        'source': 'https://onlinelibrary.wiley.com/doi/abs/10.1002/smll.75978',
        'publication_date': '2026-10-08', 'composition_key': key, 'chemistry_class': chemistry(formula),
        'numeric_target_accessed_before_lock': False,
        'prior_information': 'Published abstract identifies this as a synthesized successful battery candidate; numeric conductivity and SI not accessed before this lock.',
        'selection_blind': False, 'evaluation_scope': 'one prospective numeric-label case; not a representative external test cohort or new-law confirmation',
        'phase_process_temperature_target_status': 'pending primary full-text/SI review; do not score until matching is established',
        'prediction_target': 'reported near-room-temperature experimental log10 conductivity in S/cm; unknown bulk/total remains a limitation',
        'frozen_models': protocol['large_models'], 'predictions': predictions,
        'master_sha256': hashlib.sha256((ROOT/'data/processed/unified/measurement_records.csv').read_bytes()).hexdigest()}
    lock.write_text(json.dumps(record, indent=2))
    (out/'prediction_lock.sha256').write_text(hashlib.sha256(lock.read_bytes()).hexdigest()+'\n')
    pd.DataFrame(predictions).drop(columns=['nearest_compositions','nearest_composition_L1_distances']).to_csv(out/'frozen_predictions.csv', index=False)
    print(pd.DataFrame(predictions)[['training_panel','seed','model','log10_sigma_prediction']].to_string(index=False))


if __name__ == '__main__': main()
