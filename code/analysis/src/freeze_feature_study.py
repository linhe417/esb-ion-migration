"""Freeze development cohorts, known-label quarantine, and a prospective-test contract."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/processed/feature_study_v1'
EXP = ROOT/'experiments/feature_study_v1'
SEEDS = [17,42,2026]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True); EXP.mkdir(parents=True,exist_ok=True)
    source = ROOT/'data/processed/unified/reported_rt_candidates.csv'
    master_path = ROOT/'data/processed/unified/measurement_records.csv'
    d = pd.read_csv(source,keep_default_na=False)
    master = pd.read_csv(master_path,keep_default_na=False)
    reasons = {'obelix:mtn':'same_DOI_primary_SI_7.6_vs_master_24.6_mS_cm',
               'obelix:9rc':'same_composition_DOI_cross_source_label_conflict_pending_adjudication',
               'obelix:ik8':'same_composition_DOI_cross_source_label_conflict_pending_adjudication',
               'obelix:opo':'identified_DC_contact_affected_target_not_pooled_with_unspecified_EIS'}
    quarantine = d[d.record_id.isin(reasons)].copy()
    quarantine['quarantine_reason'] = quarantine.record_id.map(reasons)
    quarantine.to_csv(OUT/'known_issue_quarantine.csv',index=False)
    clean = d[~d.record_id.isin(reasons)].copy()
    # No primary source is edited; both legacy and conservative versions are explicit.
    d.to_csv(OUT/'legacy_rt_development.csv',index=False)
    clean.to_csv(OUT/'qualityscreened_rt_development.csv',index=False)
    used = master[['record_id','composition_id','doi_normalized','leakage_group_id']].copy()
    used.to_csv(OUT/'previously_exposed_inventory.csv',index=False)
    protocol = {'created_UTC':datetime.now(timezone.utc).isoformat(),
       'status':'frozen_before_first_RF_XGBoost_SOAP_comparison; development_only',
       'source_sha256':sha(source),'master_sha256':sha(master_path),
       'legacy_records':len(d),'qualityscreened_records':len(clean),
       'qualityscreened_compositions':int(clean.composition_id.nunique()),
       'qualityscreened_leakage_groups':int(clean.leakage_group_id.nunique()),
       'quarantine_record_ids':sorted(quarantine.record_id),
       'seeds':SEEDS,'folds':5,'split':'composition+DOI transitive groups, GroupKFold shuffle',
       'target':'log10 reported RT/near-RT experimental S/cm, heterogeneous type/temperature retained as limitation',
       'large_models':{'median':{},'Ridge':{'alpha':10},
          'RF':{'n_estimators':128,'min_samples_leaf':4,'max_features':1.0,'n_jobs':1},
          'XGBoost':{'n_estimators':256,'max_depth':3,'learning_rate':.05,'min_child_weight':5,
                     'reg_lambda':10,'subsample':1.0,'colsample_bytree':1.0,'tree_method':'hist','max_bin':128,'n_jobs':1}},
       'pilot_models':'same algorithms; fixed RF leaf=1 depth=3; XGB 64 trees depth=2 child_weight=1; no tuning',
       'SOAP':{'r_cut_A':5.0,'n_max':3,'l_max':3,'sigma_A':.5,'periodic':True,
               'centres':'Li only','site_average':'outer','compression':'off',
               'representation':'mean over up to 3 integer-occupation candidate structures; not equilibrium disorder',
               'PCA':'SOAP block only; train-fold standardization and PCA, <=16 and <=n_train-1 components'},
       'preprocessing':'fit imputers, scaling, categorical vocab and PCA on each training fold only',
       'selection':'fixed descriptors/hyperparameters, no score-based split selection',
       'known_quality_selection':'quarantine informed by previously examined labels; not a blind accuracy estimate',
       'primary_comparison':'RF vs XGBoost in qualityscreened development cohort',
       'structure_comparison':'same records and same folds for composition/structure/SOAP representations',
       'claims':'exploratory baselines and error inventory; not independent confirmation or factor discovery'}
    dest = EXP/'protocol.json'
    if dest.exists():
        old = json.loads(dest.read_text())
        for key in ['source_sha256','master_sha256','large_models','SOAP','seeds']:
            if old[key] != protocol[key]: raise RuntimeError('Frozen protocol differs; create a new version')
    else: dest.write_text(json.dumps(protocol,indent=2))
    contract = {'created_UTC':protocol['created_UTC'],'status':'eligibility_rules_only_no_external_set_locked',
        'locked_external_records':0,'exposed_inventory_sha256':sha(OUT/'previously_exposed_inventory.csv'),
        'cross_composition_test':'new primary DOI AND no composition overlap with development; purge transitive DOI/compound overlap',
        'same_composition_replication':'new primary DOI/batch with same composition; report separately, not cross-composition extrapolation',
        'label_access':'freeze material/DOI identities and predictions before retrieving external target labels',
        'selection':'candidate/descriptor/threshold selection only in development data; log all hypotheses and null outcomes',
        'final_use':'single frozen evaluation; no retuning on external targets',
        'external_sample_identity':'temperature, phase, process and measurement definition evidence required'}
    external = EXP/'external_validation_contract.json'
    if not external.exists(): external.write_text(json.dumps(contract,indent=2))
    print(json.dumps({k:protocol[k] for k in ['legacy_records','qualityscreened_records','qualityscreened_compositions','qualityscreened_leakage_groups','quarantine_record_ids']},indent=2))

if __name__ == '__main__': main()
