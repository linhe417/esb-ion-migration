"""Conservatively block previously reviewed supplementary datasets and literature DOIs from future blind tests."""
from pathlib import Path
import hashlib, json, re
import pandas as pd
from .common import ROOT

def main():
    data=ROOT/'data/processed/feature_study_v1';exp=ROOT/'experiments/feature_study_v1'
    records=[]
    core=pd.read_csv(data/'previously_exposed_inventory.csv',keep_default_na=False)
    for value in core.doi_normalized:
        for doi in value.split(';'):
            if doi:records.append({'doi':doi,'source':'core_exposed_inventory','scope':'core_labels_or_source_records_exposed'})
    for path in (ROOT/'data/processed/new_sources').glob('*.csv'):
        d=pd.read_csv(path,keep_default_na=False)
        for column in [c for c in d if 'doi' in c.lower()]:
            for value in d[column].unique():
                for doi in re.findall(r'10\.\d{4,9}/[^\s;]+',str(value).lower()):
                    records.append({'doi':doi.rstrip('.,;'),'source':str(path.relative_to(ROOT)),
                                    'scope':'previously_reviewed_supplementary_dataset'})
    for path in (ROOT/'reports').glob('*.md'):
        for doi in re.findall(r'10\.\d{4,9}/[A-Za-z0-9._;()/:-]+',path.read_text()):
            while doi.endswith(')') and doi.count(')')>doi.count('('):doi=doi[:-1]
            records.append({'doi':doi.lower().rstrip('.,;:'),'source':str(path.relative_to(ROOT)),
                            'scope':'conservative_literature_exposure_not_proof_labels_used'})
    d=pd.DataFrame(records).drop_duplicates().sort_values(['doi','source'])
    target=data/'previously_reviewed_DOIs.csv';d.to_csv(target,index=False)
    addendum={'status':'conservative_addendum_to_eligibility_rules; no external set locked',
        'registry_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'blocked_DOIs':int(d.doi.nunique()),'locked_external_records':0,
        'rule':'future external candidates must pass BOTH core composition/DOI overlap rules and this broader reviewed-DOI registry',
        'reason':'2026 supplementary experiments and literature already examined are not fresh blind tests; registry is deliberately overinclusive',
        'limitations':'a conservative project-file exposure inventory; manual history audit is still required before locking actual external candidates'}
    (exp/'external_validation_exposure_addendum.json').write_text(json.dumps(addendum,indent=2))
    print(json.dumps(addendum,indent=2))

if __name__=='__main__':main()
