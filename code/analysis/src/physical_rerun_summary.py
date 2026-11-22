"""Summary of the physical-structure rerun (2026-11-07): repair statistics, feature shifts, and
round-7 / round-8 metrics for original-full vs matched-subset vs physical (same records as subset).
Usage: python3 -m src.physical_rerun_summary
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .common import ROOT
from .paper_factors_round6 import SCALARS,RSF

PHYS=ROOT/'data/processed/physical_integer_v1'
E=ROOT/'experiments'
OUT=PHYS/'summary'
RUNS={'round7 (log sigma)':['paper_factors_round7_clean','paper_factors_round7_clean_subset','paper_factors_round7_clean_physical'],
      'round8 (Ea)':['paper_factors_round8_ea_clean','paper_factors_round8_ea_clean_subset','paper_factors_round8_ea_clean_physical']}


def main():
    OUT.mkdir(exist_ok=True);pd.set_option('display.width',250)
    m=pd.DataFrame(json.loads((PHYS/'manifest.json').read_text())['records'])
    c=pd.read_csv(E/'paper_factors_round6/cohort_features.csv')[['name','chemistry_class']]
    m=m.merge(c,on='name',how='left')
    print('== repair status (219 round-6 records)');print(pd.crosstab(m.chemistry_class,m.status,margins=True).to_string())
    r=m[m.status.eq('repaired')]
    print('LiLi min before/after (repaired): median %.2f -> %.2f; min after %.2f; moved Li per repair median %.0f'%(
        r.LiLi_min_before.median(),r.LiLi_min_after.median(),r.LiLi_min_after.min(),
        np.median([x['moved_Li'] for rep in r.repairs for x in rep])))
    print('space groups (repaired):',r.spacegroup.value_counts().head(8).to_dict())
    nr=m[m.status.eq('not_repairable')]
    print('not repairable: LiLi<1.5 %d, Li-framework<1.5 only %d'%((nr.LiLi_min_before<1.5).sum(),((nr.LiLi_min_before>=1.5)&(nr.LiFw_min_before<1.5)).sum()))
    m.drop(columns=['repairs','tried'],errors='ignore').to_csv(OUT/'repair_status.csv',index=False)
    # feature shifts on the matched records
    a=pd.read_csv(E/'paper_factors_round7_clean_subset/cohort_features.csv').set_index('name')
    b=pd.read_csv(E/'paper_factors_round7_clean_physical/cohort_features.csv').set_index('name')
    rep=[n for n in a.index if n in set(r.name)];rows=[]
    for f in SCALARS+['LiLi_min_A','Li_framework_clearance_mean_A']:
        x,y=a.loc[rep,f],b.loc[rep,f]
        rows.append({'feature':f,'n_repaired':len(rep),'spearman_orig_vs_phys':spearmanr(x,y).statistic,'median_abs_change':float((y-x).abs().median()),
            'corr_with_log_sigma_orig':spearmanr(a[f],a.log_target).statistic,'corr_with_log_sigma_phys':spearmanr(b[f],b.log_target).statistic})
    rsf_change=float(np.linalg.norm(b.loc[rep,RSF].to_numpy()-a.loc[rep,RSF].to_numpy(),axis=1).mean()/np.linalg.norm(a.loc[rep,RSF].to_numpy(),axis=1).mean())
    fs=pd.DataFrame(rows);fs.to_csv(OUT/'feature_shift.csv',index=False)
    print('\n== feature shift on',len(rep),'repaired records (of',len(a),'in the matched cohort); mean relative RSF change %.3f'%rsf_change)
    print(fs.to_string(index=False,float_format=lambda v:f'{v:.3f}'))
    unchanged=[n for n in a.index if n not in set(rep)]
    cols=SCALARS+RSF+['LiLi_min_A','Li_framework_clearance_mean_A']
    gap=float((a.loc[unchanged,cols]-b.loc[unchanged,cols]).abs().max().max())
    print('unchanged records: max |feature difference| = %.1e (extxyz stores 8 decimals; <1e-6 counts as identical): %s'%(gap,gap<1e-6))
    # metrics
    out=[]
    for target,dirs in RUNS.items():
        for label,dname in zip(['original full','original subset','physical subset'],dirs):
            p=E/dname/'metrics.csv'
            if not p.exists():continue
            q=pd.read_csv(p);s=json.loads((E/dname/'summary.json').read_text())
            q['target']=target;q['variant']=label;q['records']=s['records'];out.append(q)
    if out:
        q=pd.concat(out);q.to_csv(OUT/'metrics_comparison.csv',index=False)
        piv=q.pivot_table(index=['target','model','mode'],columns='variant',values='group_gain_dex')
        print('\n== group gain (dex or eV) by variant');print(piv.to_string(float_format=lambda v:f'{v:+.4f}'))
        pos=q.assign(pos=q.widened_lo.gt(0),nom=q.lo95.gt(0)).groupby(['target','variant']).agg(
            records=('records','first'),controls_MAE=('controls_group_MAE','mean'),nominal_positive=('nom','sum'),widened_positive=('pos','sum'),comparisons=('mode','size'))
        print('\n== summary');print(pos.to_string(float_format=lambda v:f'{v:.3f}'))


if __name__=='__main__':main()
