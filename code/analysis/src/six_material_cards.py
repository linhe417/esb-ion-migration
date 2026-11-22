"""Experimental reference cards for the six-material study (3 argyrodites + 3 garnets).

For each material: every record of the same normalized composition in the unified table
(all sources, Laskowski kept but marked unverified), audit tier, temperature, and the
held-out composition-RF prediction from the frozen feature study (group split, 3 seeds).
Primary values for the garnets come from data/raw/primary_sources/oxide_consistent_v1/curation_pilot.csv.
No label is edited; the card only collects and summarizes.
"""
import json
import numpy as np
import pandas as pd
from .common import ROOT

OUT=ROOT/'data/processed/six_material_study'
MATERIALS={
    'Li6PS5Cl':{'family':'argyrodite','anchor':None},
    'Li6PS5Br':{'family':'argyrodite','anchor':None},
    'Li6PS5I':{'family':'argyrodite','anchor':None},
    'Li6.5La3Zr1.75Mo0.25O12':{'family':'garnet','anchor':'obelix:9o6','primary':3.33e-4,
        'primary_basis':'bulk, as-prepared, RT direct (Inorg. Chem. 2015, table)','primary_doi':'10.1021/acs.inorgchem.5b01895'},
    'Li5.74La3Zr1.5Ta0.5O12':{'family':'garnet','anchor':'obelix:ueu','primary':9.03e-4,
        'primary_basis':'bulk on >97% dense hot-pressed pellets (Adv. Energy Mater. 2015); value not text-verified',
        'primary_doi':'10.1002/aenm.201500096'},
    'Nd3Zr2Al0.5Li5.5O12':{'family':'garnet','anchor':'obelix:z2s','primary':3.9e-5,
        'primary_basis':'bulk 25 C, single bulk arc (J. Mater. Chem. A 2014)','primary_doi':'10.1039/c3ta13252h'},
}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False,low_memory=False)
    flags=pd.read_csv(ROOT/'data/processed/label_audit_v2/record_flags.csv',keep_default_na=False)[['record_id','tier']]
    m=m.merge(flags,on='record_id',how='left');m['tier']=m.tier.replace('', np.nan).fillna('not_in_RT_panel')
    cif=set(pd.read_csv(ROOT/'data/processed/unified/structure_manifest.csv').record_id)
    o=pd.read_csv(ROOT/'experiments/feature_study_v1/OOF_predictions.csv',low_memory=False)
    o=o[(o.representation=='composition')&(o.model=='RF')].groupby('record_id').predicted.mean()
    rows=[];summary=[]
    for formula,info in MATERIALS.items():
        key=(m.loc[m.formula_raw.str.replace(' ','')==formula,'composition_key'].head(1).tolist() or
             m.loc[m.record_id==info.get('anchor'),'composition_key'].tolist())
        if not key:raise ValueError('composition not found: '+formula)
        g=m[m.composition_key==key[0]].copy()
        g['log10_sigma']=pd.to_numeric(g.log10_sigma_S_cm,errors='coerce')
        g['has_cif']=g.record_id.isin(cif);g['ml_pred_log10']=g.record_id.map(o)
        g['material']=formula;g['family']=info['family']
        rows.append(g[['material','family','record_id','dataset','formula_raw','doi_normalized','sigma_raw','sigma_relation',
            'temperature_raw','temperature_status','reported_rt','conductivity_type','lowest_extrapolation_temperature_K',
            'provenance_status','tier','has_cif','log10_sigma','ml_pred_log10']])
        rt=g[(g.tier.isin(['clean','caution']))&g.log10_sigma.notna()]
        allv=g[g.log10_sigma.notna()]
        per_paper=rt.groupby('doi_normalized').log10_sigma.median()
        s={'material':formula,'family':info['family'],'records_all_sources':len(g),'independent_papers_RT_clean':int(per_paper.size),
           'RT_clean_min_S_cm':10**per_paper.min() if len(per_paper) else np.nan,'RT_clean_median_S_cm':10**per_paper.median() if len(per_paper) else np.nan,
           'RT_clean_max_S_cm':10**per_paper.max() if len(per_paper) else np.nan,
           'spread_dex':float(per_paper.max()-per_paper.min()) if len(per_paper)>1 else 0.,
           'all_sources_min_S_cm':10**allv.log10_sigma.min(),'all_sources_max_S_cm':10**allv.log10_sigma.max(),
           'records_with_cif':int(g.has_cif.sum()),
           'ml_heldout_pred_S_cm':10**g.ml_pred_log10.dropna().mean() if g.ml_pred_log10.notna().any() else np.nan,
           'primary_value_S_cm':info.get('primary',np.nan),'primary_basis':info.get('primary_basis','to be chosen from a primary paper'),
           'primary_doi':info.get('primary_doi','')}
        summary.append(s)
    pd.concat(rows).to_csv(OUT/'reference_card_records.csv',index=False)
    sm=pd.DataFrame(summary);sm.to_csv(OUT/'reference_cards.csv',index=False)
    pd.set_option('display.width',250)
    print(sm.drop(columns=['primary_basis','primary_doi']).to_string(index=False,float_format=lambda x:f'{x:.3g}'))


if __name__=='__main__':main()
