"""Verify upper-bound loss against the cited primary compilation, without editing it."""
import hashlib
import json
import logging
import re
import sys
import numpy as np
import pandas as pd
from .common import ROOT, composition_key
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from pypdf import PdfReader


def source_match(row, pages):
    icsd=str(row['structure files']).removesuffix('.cif')
    key=composition_key(row.composition)
    for page in pages:
        lines=page['text'].splitlines()
        for i,line in enumerate(lines):
            if not re.search(r'(?<!\d)'+re.escape(icsd)+r'(?!\d)',line):continue
            for j in range(i,max(-1,i-8),-1):
                match=re.match(r'^\s*(\S+)\s+(<?\d+(?:\.\d+)?[Ee][+-]?\d+)\b',lines[j])
                if match is None:continue
                try:same=composition_key(match[1])==key
                except (ValueError,IndexError):same=False
                if same:
                    return {'ICSD':icsd,'source_page':page['page'],'primary_formula':match[1],
                        'primary_sigma_raw':match[2],'primary_row_context':'\n'.join(lines[j:i+1]),
                        'verified_left_censored':match[2].startswith('<'),'exact_formula_and_ICSD_match':True}
    return {'ICSD':icsd,'verified_left_censored':False,'exact_formula_and_ICSD_match':False}


def main():
    raw=ROOT/'data/raw/usmnet_2026';out=ROOT/'experiments/usmnet_source_audit';out.mkdir(parents=True,exist_ok=True)
    pdf=raw/'laskowski2023_SI.pdf'
    cache=raw/'laskowski2023_tableI_text.json'
    if cache.exists():pages=json.loads(cache.read_text())
    else:
        logging.getLogger('pypdf').setLevel(logging.CRITICAL)
        reader=PdfReader(pdf)
        pages=[{'page':i+1,'text':reader.pages[i].extract_text() or ''} for i in range(3,65)]
        cache.write_text(json.dumps(pages))
    d=pd.concat([pd.read_csv(raw/(s+'.csv')).assign(released_split=s) for s in ['train','val','test']],ignore_index=True)
    d['composition_key']=d.composition.map(composition_key)
    floor=d[d.log_target.eq(-10)]
    audit=[]
    for _,row in floor.iterrows():
        evidence=source_match(row,pages)
        audit.append({'composition':row.composition,'structure_file':row['structure files'],
            'released_split':row.released_split,'downstream_sigma_raw':str(row['target (S/cm)']),**evidence})
    a=pd.DataFrame(audit)
    a.to_csv(out/'floor_label_primary_audit.csv',index=False)
    bound_files=set(a.loc[a.verified_left_censored,'structure_file'])
    d['primary_verified_left_censored']=d['structure files'].isin(bound_files)
    d['audited_sigma_relation']=np.where(d.primary_verified_left_censored,'<','=')
    d['other_labels_primary_status']='not independently adjudicated by this narrow audit'
    d.to_csv(out/'derived_labels_with_censor_status.csv',index=False)
    overlaps=[]
    for s in ['val','test']:
        q=d[d.released_split.eq(s)];tr=d[d.released_split.eq('train')]
        overlaps.append({'released_split':s,'records':len(q),
            'composition_overlap_with_train':int(q.composition_key.isin(tr.composition_key).sum()),
            'interpretation':'composition overlap, not proof of identical crystal/sample or structural leakage'})
    pd.DataFrame(overlaps).to_csv(out/'released_split_composition_overlap.csv',index=False)
    summary={'records':len(d),'floor_point_labels':len(a),'formula_ICSD_source_matches':int(a.exact_formula_and_ICSD_match.sum()),
        'confirmed_upper_bounds_written_as_points':int(a.verified_left_censored.sum()),
        'legitimate_source_point_labels_at_floor':int((a.exact_formula_and_ICSD_match & ~a.verified_left_censored).sum()),
        'upper_bounds_by_split':a[a.verified_left_censored].groupby('released_split').size().to_dict(),
        'primary_SI_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
        'primary_SI_url':'https://authors.library.caltech.edu/records/64j4e-7fx68/files/d2ee03499a1.pdf',
        'upstream_repository_commit':'0ffadbcddbd66728a696c03e047f0de71af2de51',
        'scope':'an independently reproduced source-transformation issue; no claim of misconduct, new physics, or false published model performance',
        'external_test_case_scored':False}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
