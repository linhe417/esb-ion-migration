"""Explicit evidence/decision ledger; a passed software test cannot qualify a scientific label."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/processed/crystal_pilot'

def main():
    d = pd.read_csv(OUT/'material_catalog.csv').fillna('')
    rows = []
    for row in d.itertuples():
        k = row.record_id.split(':')[1]
        primary_numeric = k in ['kmv','mtn','deu','usu','opo','9wf']
        unresolved = []
        if not primary_numeric: unresolved.append('primary_numerical_label_not_directly_located')
        if row.measurement_temperature_K_confirmed == '': unresolved.append('exact_measurement_temperature_unconfirmed')
        unresolved.append('batch_phase_processing_correspondence_not_fully_verified')
        unresolved.append('not_an_untouched_external_validation_sample')
        if k in ['cfy','kmv','mtn','deu','usu']:
            structure_evidence = 'primary_public_structure_source'
        else:
            structure_evidence = 'upstream_unperturbed_nonclose_candidate'
        if k == 'kmv': unresolved.append('193K_structure_vs_293K_transport')
        if k == 'mtn': unresolved.append('master_label_conflict_24.6_vs_primary_7.6_mS_cm')
        if k == 'opo': unresolved.append('DC_EIS_NMR_are_separate_targets')
        if k == '9wf': unresolved.append('ball_milled_vs_annealed_structure_matching')
        rows.append({'record_id':row.record_id,'formula':row.formula,
                     'primary_numerical_label_located':primary_numeric,
                     'structure_evidence':structure_evidence,
                     'eligible_development_case':True,
                     'eligible_confirmatory_structure_conductivity_pair':False,
                     'eligible_untouched_external_test':False,
                     'unresolved_items':';'.join(unresolved)})
    a = pd.DataFrame(rows); a.to_csv(OUT/'readiness_ledger.csv',index=False)
    verified = a[a.primary_numerical_label_located & a.record_id.isin(d.loc[d.in_pilot_ml.eq(True),'record_id'])]
    d[d.record_id.isin(verified.record_id)].to_csv(OUT/'primary_numeric_development_subset.csv',index=False)
    probe_path = ROOT/'experiments/crystal_pilot/mlip_runtime_probe.json'
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else {}
    summary = {'catalog_materials':len(d),'pilot_ml_materials':int(d.in_pilot_ml.eq(True).sum()),
               'pilot_primary_numeric_verified_materials':len(verified),
               'pilot_primary_numeric_verified_DOIs':int(d[d.record_id.isin(verified.record_id)].doi.nunique()),
               'confirmatory_pairs':0,'untouched_external_samples':0,
               'MLIP_model_loaded':bool(probe.get('model_loaded')),
               'MLIP_energy_forces_evaluated':bool(probe.get('energy_forces_evaluated')),
               'MD_smoke_completed':bool(probe.get('MD_run')),
               'MD_smoke_time_ps':probe.get('MD_time_ps'),
               'MLIP_error_type':probe.get('error_type'),
               'MD_conductivity_established':False,
               'next_data_gate':'verify composition, polymorph, preparation/batch, temperature and conductivity definition; identical physical pellet is not required when same-batch phase correspondence is documented',
               'training_policy':'5-10 audited materials serve as development cases; broader training must retain composition/DOI grouping, with a separately locked future external set',
               'model_policy':'never fill missing or shape-mismatched weights; use a compatible original runtime or a validated replacement checkpoint'}
    (ROOT/'experiments/crystal_pilot/readiness_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
