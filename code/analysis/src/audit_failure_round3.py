"""Retrospective source-regime, target-tail and robustness checks on fixed predictions."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .common import ROOT

OUT=ROOT/'experiments/failure_round3'
from .fold_archive import restore as _restore_folds
for _d in (OUT, OUT/'noise3_followup', OUT/'verification_v1'): _restore_folds(_d)  # zipped intermediates (src/fold_archive.py)

def grouped_gain(frame):
    if len(frame)==0:return {}
    g=frame.groupby('leakage_group_id').gain.mean().to_numpy()
    rng=np.random.default_rng(331106);bs=g[rng.integers(0,len(g),size=(10000,len(g)))].mean(axis=1)
    return {'records':int(frame.record_id.nunique()),'groups':len(g),'group_gain_dex':float(g.mean()),
        'conditional_lo95':float(np.quantile(bs,.025)),'conditional_hi95':float(np.quantile(bs,.975)),
        'conditional_lo98_75':float(np.quantile(bs,.00625)),'conditional_hi98_75':float(np.quantile(bs,.99375))}

def run():
    data=pd.read_csv(ROOT/'data/processed/feature_study_v1/qualityscreened_rt_development.csv',keep_default_na=False)
    evidence=pd.read_csv(OUT/'source_evidence_links.csv')
    shared=pd.read_csv(ROOT/'experiments/feature_study_v1/shared_error_development_cases.csv')
    p=pd.read_csv(OUT/'outer_predictions.csv')
    d=data.merge(evidence,on='record_id',validate='one_to_one')
    d['flag']=d.same_comp_DOI_highT_source_evidence.eq(1)
    d['shared']=d.record_id.isin(shared.record_id)
    per=d.groupby('flag').agg(records=('record_id','size'),compositions=('composition_id','nunique'),
        groups=('leakage_group_id','nunique'),shared_cases=('shared','sum'),shared_rate=('shared','mean'),median_log_sigma=('log10_sigma_S_cm','median'))
    per.to_csv(OUT/'source_regime_descriptive.csv')
    # Cluster bootstrap for crude association. This is not a causal effect or discovery test.
    blocks=[]
    for _,g in d.groupby('leakage_group_id'):
        a=g[g.flag];b=g[~g.flag]
        blocks.append([len(a),a.shared.sum(),len(b),b.shared.sum()])
    blocks=np.array(blocks,float);rng=np.random.default_rng(31106)
    sums=blocks[rng.integers(0,len(blocks),(10000,len(blocks)))].sum(axis=1)
    diff=sums[:,1]/np.maximum(sums[:,0],1)-sums[:,3]/np.maximum(sums[:,2],1)
    association={'crude_risk_difference':float(per.loc[True,'shared_rate']-per.loc[False,'shared_rate']),
        'cluster_lo95':float(np.quantile(diff,.025)),'cluster_hi95':float(np.quantile(diff,.975)),
        'scope':'retrospective association, low-conductivity confounding unresolved, not causal'}
    # Target-band matching is diagnostic ONLY; observed sigma is never a forecast input.
    d['target_band']=np.floor(d.log10_sigma_S_cm.to_numpy(float)).astype(int)
    bands=[]
    for band,q in d.groupby('target_band'):
        a=q[q.flag];b=q[~q.flag]
        if len(a) and len(b):
            bands.append({'lower_log_sigma':int(band),'flagged':len(a),'unflagged':len(b),
                'flagged_shared_rate':float(a.shared.mean()),'unflagged_shared_rate':float(b.shared.mean()),
                'risk_difference':float(a.shared.mean()-b.shared.mean())})
    bd=pd.DataFrame(bands);bd.to_csv(OUT/'target_band_diagnostic.csv',index=False)
    association['flag_weighted_within_band_risk_difference']=float(np.average(bd.risk_difference,weights=bd.flagged))
    # Exact-composition/DOI matching may link different specimens; never promote it to proof.
    d.to_csv(OUT/'annotated_development_records.csv',index=False)
    q=p.pivot(index=['seed','record_id','leakage_group_id','observed'],columns='mode',values='corrected_prediction').reset_index()
    q=q.merge(d[['record_id','flag','chemistry_class']],on='record_id',validate='many_to_one')
    q['gain']=abs(q.observed-q.controls)-abs(q.observed-q.provenance)
    rows=[]
    masks={'all':np.ones(len(q),bool),'observed_above_minus12':q.observed.gt(-12),
           'observed_above_minus10':q.observed.gt(-10),'source_flagged':q.flag,'source_unflagged':~q.flag,
           'oxide':q.chemistry_class.eq('oxide / oxyanion'),'sulfide':q.chemistry_class.eq('sulfide / thioanion')}
    gains=q.groupby('leakage_group_id').gain.mean().sort_values(ascending=False)
    masks['drop_5_most_favourable_groups']=~q.leakage_group_id.isin(gains.head(5).index)
    for name,mask in masks.items():rows.append({'subset':name,**grouped_gain(q[mask])})
    # Deduplicate identical composition/DOI/target source assertions for sensitivity.
    reduced=q.merge(d[['record_id','composition_id','doi_normalized']],on='record_id',validate='many_to_one')
    reduced=reduced.groupby(['seed','composition_id','doi_normalized','leakage_group_id','observed'],as_index=False).gain.mean()
    reduced['record_id']=reduced.composition_id+'|'+reduced.doi_normalized+'|'+reduced.observed.astype(str)
    rows.append({'subset':'deduplicated_target_assertions',**grouped_gain(reduced)})
    pd.DataFrame(rows).to_csv(OUT/'provenance_sensitivity.csv',index=False)
    # Constant-predictor null: a shared experimental target alone can induce common failures.
    members=pd.read_csv(ROOT/'experiments/feature_study_v1/fold_membership.csv')
    members=members[members.panel.eq('qualityscreened_RT_composition')]
    indexed=data.set_index('record_id');null=[]
    for (seed,fold),g in members.groupby(['seed','fold']):
        train=indexed.loc[g.loc[g.role.eq('train'),'record_id']]
        test=indexed.loc[g.loc[g.role.eq('test'),'record_id']]
        value=float(train.log10_sigma_S_cm.median())
        null.extend({'seed':int(seed),'record_id':rid,'error_dex':value-float(y)}
                    for rid,y in zip(test.index,test.log10_sigma_S_cm))
    nd=pd.DataFrame(null);null_count=0
    for _,g in nd.groupby('record_id'):
        if g.error_dex.min()>1 or g.error_dex.max() < -1:null_count+=1
    result={'association':association,'same_target_constant_model_null_common_failures':null_count,
        'actual_three_model_three_seed_common_failures':len(shared),
        'interpretation':'agreement or common directional errors alone do not establish physical mechanisms',
        'observed_sigma_in_forecast_features':False,'original_source_master_edited':False,
        'outer_predictions_sha256':hashlib.sha256((OUT/'outer_predictions.csv').read_bytes()).hexdigest()}
    (OUT/'audit_summary.json').write_text(json.dumps(result,indent=2))
    print(per.to_string());print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(result,indent=2))

if __name__=='__main__':run()
