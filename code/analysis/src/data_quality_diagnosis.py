"""Is the null factor search a data problem? Noise floor, error concentration, detection power.

A. Independent-publication spread of the same composition among the 1393 RT candidates.
B. Where the round-6 control model errors sit (label band, fractional stoichiometry).
C. Positive controls through the exact round-6 harness and bar (33-comparison widening):
   experimental activation energy, and synthetic features y + N(0, s^2).
"""
import hashlib
import json
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import itertools
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT,composition
from .run_feature_benchmarks import preprocess,estimator

OUT=ROOT/'experiments/data_quality_diagnosis'
RT=ROOT/'data/processed/unified/reported_rt_candidates.csv'
R6=ROOT/'experiments/paper_factors_round6'
SYNTHETIC=[.5,1.,2.,4.]


def dois(x):return frozenset(s for s in str(x).split(';') if s and s!='nan')


def publication_pairs(rt):
    """All pairs of per-(composition, publication) medians with disjoint DOI sets."""
    rows=[]
    for comp,g in rt.groupby('composition_key'):
        per=g.groupby('doi_normalized').agg(log=('log10_sigma_S_cm','median'),n=('record_id','size'),
            datasets=('dataset',lambda s:';'.join(sorted(set(s))))).reset_index()
        per=per[per.doi_normalized.map(bool)]
        for a,b in itertools.combinations(per.itertuples(),2):
            if dois(a.doi_normalized)&dois(b.doi_normalized):continue
            rows.append({'composition_key':comp,'doi_a':a.doi_normalized,'doi_b':b.doi_normalized,
                'datasets_a':a.datasets,'datasets_b':b.datasets,'log_a':a.log,'log_b':b.log,'abs_delta_dex':abs(a.log-b.log)})
    return pd.DataFrame(rows)


def within_publication(rt):
    rows=[]
    for (comp,doi),g in rt[rt.doi_normalized.map(bool)].groupby(['composition_key','doi_normalized']):
        if len(g)>1:rows.append({'composition_key':comp,'doi':doi,'n':len(g),'range_dex':float(g.log10_sigma_S_cm.max()-g.log10_sigma_S_cm.min())})
    return pd.DataFrame(rows)


def noise_summary(p,label):
    per=p.groupby('composition_key').abs_delta_dex.median()
    med=float(per.median());mean_pair=float(p.abs_delta_dex.mean())
    return {'set':label,'pairs':len(p),'compositions':int(per.size),'median_abs_delta_per_composition':med,
        'mean_abs_delta_all_pairs':mean_pair,'fraction_pairs_over_1dex':float((p.abs_delta_dex>1).mean()),
        'implied_noise_sd_robust':med/(0.6745*np.sqrt(2)),
        'implied_irreducible_MAE_gaussian':med/(0.6745*np.sqrt(2))*np.sqrt(2/np.pi)}


def fractional(formula):
    c=composition(formula);return any(abs(v-round(v))>1e-6 for v in c.values())


def gains(p,modes,n_comp,seed=71106):
    out=[]
    for name,g in p.groupby('model'):
        z=g.pivot(index=['seed','name','group','observed'],columns='mode',values='prediction').reset_index()
        for mode in modes:
            v=z.assign(gain=abs(z.observed-z.controls)-abs(z.observed-z[mode])).groupby('group').gain.mean().to_numpy()
            bs=v[np.random.default_rng(seed).integers(0,len(v),size=(5000,len(v)))].mean(1)
            out.append({'model':name,'mode':mode,'group_gain_dex':v.mean(),'lo95':np.quantile(bs,.025),'hi95':np.quantile(bs,.975),
                'widened_lo':np.quantile(bs,.025/n_comp),'widened_hi':np.quantile(bs,1-.025/n_comp)})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # A. noise floor among independent publications
    rt=pd.read_csv(RT,keep_default_na=False,low_memory=False)
    rt['log10_sigma_S_cm']=pd.to_numeric(rt.log10_sigma_S_cm)
    pairs=publication_pairs(rt);pairs.to_csv(OUT/'publication_pairs.csv',index=False)
    pairs['near_identical']=pairs.abs_delta_dex<.005
    within=within_publication(rt);within.to_csv(OUT/'within_publication_spread.csv',index=False)
    noise=[noise_summary(pairs,'all cross-publication pairs'),
        noise_summary(pairs[~pairs.near_identical],'excluding near-identical values (possible re-reported copies)')]
    # B. where round-6 control errors sit
    c=pd.read_csv(R6/'cohort_features.csv')
    pred=pd.read_csv(R6/'predictions.csv');ctrl=pred[pred['mode']=='controls']
    rec=ctrl.groupby(['model','name','observed']).prediction.mean().reset_index()
    rec['abs_err']=abs(rec.observed-rec.prediction)
    rec=rec.merge(c[['name','composition','leakage_group_id']],on='name')
    rec['fractional_stoichiometry']=rec.composition.map(fractional)
    rec['band']=pd.cut(rec.observed,[-99,-8,-5,-3,99],labels=['<1e-8','1e-8..1e-5','1e-5..1e-3','>1e-3'])
    band=rec.groupby(['model','band'],observed=True).agg(records=('abs_err','size'),MAE=('abs_err','mean'),
        error_share=('abs_err','sum')).reset_index()
    band['error_share']=band.error_share/band.groupby('model').error_share.transform('sum')
    frac=rec.groupby(['model','fractional_stoichiometry']).agg(records=('abs_err','size'),MAE=('abs_err','mean')).reset_index()
    band.to_csv(OUT/'error_by_label_band.csv',index=False);frac.to_csv(OUT/'error_by_stoichiometry.csv',index=False)
    # C. positive controls through the round-6 harness
    d=c.copy();rng=np.random.default_rng(77000)
    for s in SYNTHETIC:d[f'synthetic_sd{s:g}']=d.log_target+rng.normal(scale=s,size=len(d))
    d['activation_energy_eV']=d['Arrhenius Barrier (eV)']
    controls=[x for x in d if x.startswith('fraction_')]+['volume_per_atom_A3','Li_density_A3_inv','Li_framework_clearance_mean_A','r_3D_A']
    extra={'activation_energy':['activation_energy_eV'],**{f'synthetic_sd{s:g}':[f'synthetic_sd{s:g}'] for s in SYNTHETIC}}
    modes={'controls':controls,**{k:controls+v for k,v in extra.items()}}
    prior=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    rows=[]
    with threadpool_limits(limits=1):
     for seed in [17,42,2026]:
      for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,groups=d.leakage_group_id)):
        if set(d.iloc[tr].composition_key)&set(d.iloc[te].composition_key):raise ValueError('Composition leakage')
        for name in ['Ridge','RF','XGBoost']:
         for mode,cols in modes.items():
            m=Pipeline([('t',preprocess(cols,['chemistry_class'],[])),('r',estimator(name,seed+fold,False,prior))])
            m.fit(d.iloc[tr],d.iloc[tr].log_target.to_numpy(float));pr=m.predict(d.iloc[te])
            rows.extend({'seed':seed,'fold':fold,'model':name,'mode':mode,'name':d.iloc[k]['name'],'group':int(d.iloc[k].leakage_group_id),
                'observed':float(d.iloc[k].log_target),'prediction':float(v)} for k,v in zip(te,pr))
        print('positive controls',seed,fold,flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'positive_control_predictions.csv',index=False)
    met=gains(p,list(extra),33)
    # translate synthetic strength into correlation with the control-model residual
    feat=d[['name','log_target','activation_energy_eV']+[f'synthetic_sd{s:g}' for s in SYNTHETIC]]
    feat=feat.rename(columns={c:'feat__'+c for c in feat if c not in ['name','log_target']})
    z=p.pivot_table(index=['model','name'],columns='mode',values='prediction').reset_index().merge(feat,on='name')
    corr=[]
    for name,g in z.groupby('model'):
        resid=g.log_target-g.controls
        for k in extra:
            col='feat__'+('activation_energy_eV' if k=='activation_energy' else k)
            ok=g[col].notna();corr.append({'model':name,'mode':k,'corr_with_control_residual':float(np.corrcoef(g.loc[ok,col],resid[ok])[0,1])})
    met=met.merge(pd.DataFrame(corr),on=['model','mode']);met.to_csv(OUT/'positive_control_metrics.csv',index=False)
    # Round-6 scalar candidates on the same scale: correlation with the round-6 control residual.
    r6=ctrl.groupby(['model','name','observed']).prediction.mean().reset_index().merge(c,on='name')
    cand=[]
    for name,g in r6.groupby('model'):
        resid=g.observed-g.prediction
        for col in ['Li_q6_mean','Li_q6_std','Li_first_shell_distortion','Li_CN_mean','Li_X_first_shell_mean_A',
                'Li_environment_entropy','Li_hop_graph_entropy_rate']:
            cand.append({'model':name,'candidate':col,'corr_with_control_residual':float(np.corrcoef(g[col],resid)[0,1])})
    pd.DataFrame(cand).to_csv(OUT/'round6_candidate_residual_correlation.csv',index=False)
    summary={'noise_floor':noise,'within_publication_groups':len(within),
        'within_publication_median_range_dex':float(within.range_dex.median()) if len(within) else None,
        'near_identical_cross_publication_pairs':int(pairs.near_identical.sum()),
        'control_MAE_219':rec.groupby('model').abs_err.mean().round(4).to_dict(),
        'detected_under_round6_bar':met.loc[met.widened_lo>0,['model','mode']].to_dict('records'),
        'cohort_sha256':hashlib.sha256((R6/'cohort_features.csv').read_bytes()).hexdigest()}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,default=str))
    pd.set_option('display.width',200)
    print(pd.DataFrame(noise).round(3).to_string(index=False))
    print(band.round(3).to_string(index=False));print(frac.round(3).to_string(index=False))
    print(met.round(4).to_string(index=False));print(json.dumps(summary,indent=2,default=str))


if __name__=='__main__':main()
