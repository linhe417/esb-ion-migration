"""High-temperature-only features for conditional room-temperature error forecasts.

Existing physics baseline, not a novel MND claim. Same-sample identity and direct
RT status are unverified. Extra high-T experimental observations are inputs.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .common import ROOT
from .shared_failures import OUT as PRIOR

OUT=ROOT/'experiments/thermal_factors_v2'
KB=8.617333262145e-5
BASE=['linear_thermal_residual_prediction','p_std','nearest_composition_L1','n_high_T',
      'high_T_span_K','linear_extrapolation_leverage','high_T_fit_RMSE','has_curvature']
NEW=['apparent_Ea_eV','high_branch_Ea_change_eV','quadratic_minus_linear_RT_log_sigma']

def fit_high_temperature(high,query_T,form='sigma_T'):
    """The input contains only >308.15K points; no RT conductivity is accepted."""
    if not np.all(high.temperature_K.to_numpy(float)>308.15):raise ValueError('RT data in high-T feature fitting')
    # Multiple values at one temperature are retained in the source lists and
    # summarized by a median for this provisional series, not deduped as samples.
    h=high.groupby('temperature_K').log10_sigma_S_cm.median().reset_index().sort_values('temperature_K')
    if len(h)<3:raise ValueError('at least3 distinct high-temperature points required')
    t=h.temperature_K.to_numpy(float);x=1000/t
    z=h.log10_sigma_S_cm.to_numpy(float)+(np.log10(t) if form=='sigma_T' else 0)
    center=x.mean();scale=x.std();u=(x-center)/scale;q=(1000/query_T-center)/scale
    design=np.column_stack([np.ones(len(u)),u]);coef=np.linalg.lstsq(design,z,rcond=None)[0]
    lin=float(np.array([1,q])@coef);slope=coef[1]/scale
    ea=-slope*1000*KB*np.log(10)
    rmse=float(np.sqrt(np.mean((z-design@coef)**2)))
    leverage=float(np.array([1,q])@np.linalg.pinv(design.T@design)@np.array([1,q]))
    curve=np.nan;de=np.nan
    if len(h)>=4:
        quad=np.column_stack([np.ones(len(u)),u,u*u]);cq=np.linalg.lstsq(quad,z,rcond=None)[0]
        curve=float(np.array([1,q,q*q])@cq-lin)
        n=len(t)//2
        def local_e(idx):
            b=np.polyfit(x[idx],z[idx],1)[0]
            return -b*1000*KB*np.log(10)
        de=float(local_e(slice(0,n))-local_e(slice(len(t)-n,len(t))))
    return {'apparent_Ea_eV':float(ea),'high_branch_Ea_change_eV':de,
            'quadratic_minus_linear_RT_log_sigma':curve,
            'linear_RT_log_sigma':lin-(np.log10(query_T) if form=='sigma_T' else 0),
            'n_high_T':len(h),'high_T_span_K':float(t.max()-t.min()),
            'linear_extrapolation_leverage':leverage,'high_T_fit_RMSE':rmse,'has_curvature':int(len(h)>=4),
            'RT_query_T_K':float(query_T),'min_feature_T_K':float(t.min())}

def feature_table(form):
    d=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False)
    q=d[(d.dataset=='liion')&d.eligible_primary_clean_numeric].copy()
    q['temperature_K']=pd.to_numeric(q.measurement_temperature_K)
    q['log10_sigma_S_cm']=pd.to_numeric(q.log10_sigma_S_cm)
    rows=[]
    for (comp,doi),g in q.groupby(['composition_id','doi_normalized']):
        high=g[g.temperature_K>308.15]
        rt=g[g.temperature_K.between(288.15,308.15)]
        if high.temperature_K.nunique()<3 or rt.empty:continue
        for r in rt.itertuples():
            f=fit_high_temperature(high,r.temperature_K,form)
            rows.append({'record_id':r.record_id,'composition_id':comp,'doi':doi,'leakage_group_id':r.leakage_group_id,
                         'form':form,'formula':r.formula_raw,'high_T_record_ids':';'.join(high.record_id),
                         'same_sample_verified':False,'direct_RT_measurement_verified':False,**f})
    return pd.DataFrame(rows).set_index('record_id')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'date':'2026-11-06','primary_form':'log10(sigma*T) vs1000/T','sensitivity_form':'log10(sigma) vs1000/T',
       'feature_only_temperature':'T>308.15K; minimum3 unique points; curvature minimum4',
       'RT_sigma_used_in_feature_fitting':False,'controls':BASE,'additional_candidates':NEW,
       'validation':'Reuse composition-panel outer/inner OOF residual targets; fit residual forecaster on inner training rows with high-T features',
       'model':'median imputation+scaling+Ridge alpha10; no tuning','panels':['sigma_T','sigma'],
       'novelty':'Ea, Arrhenius curvature, extrapolation leverage and Meyer-Neldel concepts are existing methods, not original discoveries',
       'literature_collision':'10.1002/anie.4940262 already proposes a non-Arrhenius transport descriptor',
       'limitations':['40 RT source rows,37 composition/DOI groups,21 leakage groups in primary source snapshot',
         'Same-sample identity across temperatures unverified; RT may have been extrapolated by original authors',
         'This is high-T-assisted error prediction, not prediction from static structure alone',
         'Only19 series have at least4 high-T points over at least50K; curvature evidence is weak',
         'Conditional cluster intervals do not include discovery history or re-fitting uncertainty']}
    p=OUT/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=protocol:raise ValueError('Protocol changed')
    else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    output=[]
    for form in ['sigma_T','sigma']:
        ft=feature_table(form);ft.to_csv(OUT/f'high_T_only_features_{form}.csv')
        rng=np.random.default_rng(611061)
        noise=pd.DataFrame(rng.normal(size=(len(ft),len(NEW))),index=ft.index,columns=['noiseT_'+str(j) for j in range(len(NEW))])
        for seed in [17,42,2026]:
            for fold in range(5):
                stem=f'composition_seed{seed}_fold{fold}'
                train=pd.read_csv(PRIOR/'folds'/f'{stem}_inner_targets.csv').set_index('record_id')
                test=pd.read_csv(PRIOR/'folds'/f'{stem}_meta.csv')
                test=test[test['mode'].eq('controls_physical')].set_index('record_id')
                ti=train.index.intersection(ft.index);vi=test.index.intersection(ft.index)
                if len(vi)==0:continue
                if len(ti)<8:raise RuntimeError('insufficient thermal reference rows in outer training set')
                a=train.loc[ti].join(ft.drop(columns=['leakage_group_id'])).join(noise)
                b=test.loc[vi].join(ft.drop(columns=['leakage_group_id'])).join(noise)
                a['linear_thermal_residual_prediction']=a.linear_RT_log_sigma-a.p_median
                b['p_std']=b.base_model_disagreement
                b['linear_thermal_residual_prediction']=b.linear_RT_log_sigma-b.base_ensemble_prediction
                for mode,cols in [('baseline',BASE),('thermal_extra',BASE+NEW),('noise_extra',BASE+list(noise.columns))]:
                    model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=10))
                    model.fit(a[cols],a.inner_OOF_residual_target);corr=model.predict(b[cols])
                    for j,rid in enumerate(vi):
                        output.append({'form':form,'seed':seed,'fold':fold,'record_id':rid,'leakage_group_id':b.at[rid,'leakage_group_id'],
                                       'mode':mode,'observed':b.at[rid,'observed'],
                                       'prediction':b.at[rid,'base_ensemble_prediction']+corr[j],
                                       'linear_Arrhenius_prediction':b.at[rid,'linear_RT_log_sigma'],
                                       'base_ML_prediction':b.at[rid,'base_ensemble_prediction']})
        print(form,'thermal rows',len(ft),'groups',ft.leakage_group_id.nunique(),flush=True)
    o=pd.DataFrame(output);o.to_csv(OUT/'outer_predictions.csv',index=False)
    p=o.pivot(index=['form','seed','record_id','leakage_group_id','observed'],columns='mode',values='prediction').reset_index()
    results=[]
    for form,g in p.groupby('form'):
        for mode in ['thermal_extra','noise_extra']:
            gain=abs(g.observed-g.baseline)-abs(g.observed-g[mode])
            cluster=g.assign(gain=gain).groupby('leakage_group_id').gain.mean().to_numpy()
            rng=np.random.default_rng(61106);boot=cluster[rng.integers(0,len(cluster),size=(10000,len(cluster)))].mean(axis=1)
            results.append({'form':form,'mode':mode,'RT_records':g.record_id.nunique(),'groups':len(cluster),
               'row_gain_dex':gain.mean(),'group_gain_dex':cluster.mean(),
               'lo95':np.quantile(boot,.025),'hi95':np.quantile(boot,.975)})
    r=pd.DataFrame(results);r.to_csv(OUT/'metrics.csv',index=False);print(r.to_string(index=False))

if __name__=='__main__':run()
