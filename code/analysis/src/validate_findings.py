"""Source-overlap checks, normalized-formula split audit, and negative controls."""
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import ROOT,RAW,OUT,composition_key,connected_groups
from audit_data import doi_key
from build_features import build

def main():
    d=pd.read_csv(OUT/'cleaned_dataset.csv').fillna({'doi_key':''})
    d['component']=connected_groups(d)
    train=d[d.official_split.eq('train')]; test=d[d.official_split.eq('test')]
    shared=set(train.composition_key)&set(test.composition_key)
    d[d.composition_key.isin(shared)].to_csv(OUT/'official_composition_overlap.csv',index=False)
    e=d[d.eligible_exact_label].reset_index(drop=True)
    x=build(e,'composition_cell'); y=e.log10_sigma.to_numpy()
    tr=np.flatnonzero(e.official_split.eq('train')); te=np.flatnonzero(e.official_split.eq('test'))
    purge=tr[~e.iloc[tr].component.isin(e.iloc[te].component).to_numpy()]
    effects=[]
    for seed in [17,42,2026]:
        for setting,idx in [('official',tr),('purged_official',purge),('permuted_train_negative_control',tr)]:
            target=y[idx].copy()
            if setting.startswith('permuted'): target=np.random.default_rng(seed).permutation(target)
            model=make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(n_estimators=128,min_samples_leaf=3,n_jobs=1,random_state=seed))
            model.fit(x.iloc[idx],target); pred=model.predict(x.iloc[te])
            effects.append({'seed':seed,'setting':setting,'n_train':len(idx),'n_test':len(te),'mae_dex':float(np.abs(y[te]-pred).mean())})
    pd.DataFrame(effects).to_csv(ROOT/'experiments/official_purge_negative_control.csv',index=False)
    external={ 'status':'not downloaded'}
    path=RAW/'mchaffie_conductivity.csv'
    if path.exists():
        verified_license='No explicit license displayed on Caltech record; retain local research copy; do not assume CC-BY-4.0.'
        metadata_path=RAW/'new_sources/caltech_record_metadata.json'
        if metadata_path.exists():
            rights=json.loads(metadata_path.read_text()).get('metadata',{}).get('rights',[])
            if any(r.get('id')=='cc0-1.0' for r in rights):
                verified_license='CC0-1.0, verified from official Caltech record API metadata'
        m=pd.read_csv(path)
        rejected=[]
        def safe_key(formula):
            try: return composition_key(formula)
            except (ValueError,IndexError):
                rejected.append({'formula':formula,'action':'exclude from formula matching only; composite, phase prefix or malformed formula requires manual review'})
                return None
        m['composition_key']=m.compound.map(safe_key); m['doi_key']=m.conductivity_doi.map(doi_key)
        pd.DataFrame(rejected,columns=['formula','action']).to_csv(OUT/'external_formula_matching_exclusions.csv',index=False)
        m['log10_sigma']=np.log10(pd.to_numeric(m.conductivity_siemens_per_cm,errors='coerce'))
        # A record with a shared composition AND paper is an overlapping source, not validation.
        a=e.groupby(['composition_key','doi_key']).agg(obelix_log10=('log10_sigma','median'),obelix_n=('ID','size')).reset_index()
        b=m.groupby(['composition_key','doi_key']).agg(mchaffie_log10=('log10_sigma','median'),mchaffie_n=('compound','size')).reset_index()
        cross=a.merge(b,on=['composition_key','doi_key'],how='inner'); cross['delta_dex']=cross.obelix_log10-cross.mchaffie_log10
        cross.to_csv(OUT/'cross_dataset_shared_sources.csv',index=False)
        temp=pd.to_numeric(m.lowest_extrapolation_temperature_K,errors='coerce')
        external={'n_records':len(m),'formula_matching_exclusions':len(rejected),'shared_composition_doi_groups':len(cross),
            'shared_groups_abs_delta_gt_1dex':int(cross.delta_dex.abs().gt(1).sum()),
            'median_abs_delta_dex':float(cross.delta_dex.abs().median()),
            'numeric_lowest_temperature':int(temp.notna().sum()),'lowest_temperature_gt_308K':int(temp.gt(308).sum()),
            'interpretation':'Overlapping literature sources; dataset agreement check only, not independent validation.',
            'license':verified_license,
            'url':'https://data.caltech.edu/records/23mvv-6gk43/files/ionic_conductivity_database.csv',
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    summary={'normalized_compositions_cross_official_split':len(shared),'records_involved':int(d.composition_key.isin(shared).sum()),
        'same_composition_different_phase_warning':'Composition overlap alone is not proof of structure overlap or material performance inflation.',
        'external_dataset':external}
    (ROOT/'experiments/validation_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2)); print(pd.DataFrame(effects).to_string(index=False))
if __name__=='__main__': main()
