"""Explicit, narrowly scoped annotations anchored to downloaded primary sources."""
from pathlib import Path
import hashlib,json
from .common import ROOT

def main():
    raw=ROOT/'data/raw/failure_round3_primary';out=ROOT/'data/processed/failure_round3';out.mkdir(exist_ok=True)
    text=(raw/'saha_HAL.txt').read_text()
    if 'extrapolation of the Arrhenius plot' not in text or '200 - 375' not in text:
        raise RuntimeError('Expected primary-source evidence not found')
    paper=raw/'saha_HAL.html'
    barium=raw/'barium_primary.html'
    if '589' not in barium.read_text() or '724' not in barium.read_text():raise RuntimeError('Barium temperature evidence absent')
    records=[{'record_id':'obelix:5zv','doi':'10.1021/acs.chemmater.7b05139',
        'formula':'Li4Zn(PO4)2','phase':'alpha','component':'bulk',
        'primary_RT_value_S_cm_approx':5.5e-18,'master_value_S_cm':5.55e-18,
        'direct_RT_measurement':False,'classification':'primary_explicit_highT_Arrhenius_extrapolation',
        'measured_fit_interval_K':[473.15,648.15],
        'evidence_location':'Author manuscript methods and Ionic Conductivity section; SI Figure S7(a)',
        'source_url':'https://hal.science/hal-01778015/document',
        'local_source_path':str(paper.relative_to(ROOT)),'source_sha256':hashlib.sha256(paper.read_bytes()).hexdigest(),
        'inference':'database value is a bulk RT extrapolation, not a direct RT measurement; extrapolation is not thereby proved wrong',
        'cross_source_same_specimen_verified':False},
      {'record_id':'obelix:kfp','doi':'10.1007/s11581-014-1261-6','formula':'Li2BaP2O7',
        'phase':'monoclinic C2/c','component':'DC electrical transport; Li transference unverified',
        'primary_RT_value_S_cm_approx':None,'master_value_S_cm':1.59881e-17,
        'direct_RT_measurement':None,'direct_RT_measurement_documented_in_available_primary_abstract':False,
        'classification':'primary_highT_measurement_range_confirmed; exact_RT_label_derivation_not_located',
        'measurement_interval_K':[589,724],
        'evidence_location':'Publisher abstract; subscription full text not obtained',
        'source_url':'https://link.springer.com/article/10.1007/s11581-014-1261-6',
        'local_source_path':str(barium.relative_to(ROOT)),'source_sha256':hashlib.sha256(barium.read_bytes()).hexdigest(),
        'inference':'do not treat the database RT number as primary-confirmed direct Li+ conductivity; polaron discussion is not proof of carrier species',
        'cross_source_same_specimen_verified':False}]
    (out/'primary_evidence_annotations.json').write_text(json.dumps(records,indent=2))
    old=raw/'primary_evidence_annotations.json'
    if old.exists():
        # The first local annotation draft was over-specific for the second case.
        draft=json.loads(old.read_text())
        for r in draft.get('annotations',[]):
            if r['record_id']=='obelix:kfp':
                r['direct_RT_measurement']=None
                r['direct_RT_measurement_documented_in_available_abstract']=False
                r['note']='Only high-T range established from abstract; exact database RT derivation remains unverified'
        old.write_text(json.dumps(draft,indent=2))
    print('Curated primary evidence: one explicit RT extrapolation; one unresolved RT-label derivation')

if __name__=='__main__':main()
