"""Exploratory target switch; frozen clean cohort, no conductivity as input."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT
from .paper_factors_round6 import SCALARS,RSF
from .run_feature_benchmarks import preprocess,estimator

OUT=ROOT/'experiments/alternative_target_round8'

def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'experiments/paper_factors_round7_clean/cohort_features.csv'
    original=pd.read_csv(source)
    ea=pd.to_numeric(original['Arrhenius Barrier (eV)'],errors='coerce')
    keep=np.isfinite(ea)&ea.gt(0)
    original.assign(target_available=keep).to_csv(OUT/'eligibility.csv',index=False)
    d=original.loc[keep].copy().reset_index(drop=True)
    d['target_eV']=ea[keep].to_numpy()
    comp=[c for c in d if c.startswith('fraction_')]
    geom=['volume_per_atom_A3','Li_density_A3_inv','Li_framework_clearance_mean_A','r_3D_A']
    for i in range(3):d[f'negative_noise_{i}']=np.random.default_rng(88000+i).normal(size=len(d))
    modes={'composition':(comp,[]),'geometry':(comp+geom,[]),'scalars':(comp+geom+SCALARS,[]),
           'rsf':(comp+geom,RSF),'noise3':(comp+geom+[f'negative_noise_{i}' for i in range(3)],[])}
    protocol={'status':'exploratory target switch after earlier conductivity results were seen',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'target':'released Arrhenius Barrier (eV), finite positive only; compilation labels, primary provenance not fully verified',
        'prohibited_inputs':['log_target','target (S/cm)','Arrhenius Barrier (eV)'],
        'split':'existing transitive composition/publication groups, restricted to eligible records',
        'models':['Ridge','RF','XGBoost'],'seeds':[17,42,2026],'folds':5,
        'modes':modes,'metric':'group equal-weight MAE in eV; paired group bootstrap over seed-averaged losses',
        'comparisons':15,'external_validation':False,
        'caveat':'Apparent experimental activation energy is not a pure migration barrier and is not proven process independent.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    d.to_csv(OUT/'cohort_features.csv',index=False)
    prior=json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())
    rows=[];members=[]
    with threadpool_limits(limits=1):
      for seed in protocol['seeds']:
       for fold,(tr,te) in enumerate(GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,groups=d.leakage_group_id)):
        assert not set(d.iloc[tr].composition_key)&set(d.iloc[te].composition_key)
        assert not set(d.iloc[tr].doi_normalized)&set(d.iloc[te].doi_normalized)
        for role,ix in [('train',tr),('test',te)]:
            members.extend({'seed':seed,'fold':fold,'role':role,'name':d.iloc[i]['name'],'composition_key':d.iloc[i].composition_key,'doi':d.iloc[i].doi_normalized,'group':int(d.iloc[i].leakage_group_id)} for i in ix)
        for modelname in protocol['models']:
         predictions={'median':np.full(len(te),np.median(d.iloc[tr].target_eV))}
         for mode,(cols,rsf) in modes.items():
            assert not set(cols+rsf)&set(protocol['prohibited_inputs'])
            m=Pipeline([('t',preprocess(cols,['chemistry_class'],rsf)),('r',estimator(modelname,seed+fold,False,prior))])
            m.fit(d.iloc[tr],d.iloc[tr].target_eV)
            predictions[mode]=m.predict(d.iloc[te])
         for mode,pred in predictions.items():
            rows.extend({'seed':seed,'fold':fold,'model':modelname,'mode':mode,'name':d.iloc[i]['name'],'group':int(d.iloc[i].leakage_group_id),'observed':d.iloc[i].target_eV,'prediction':float(v)} for i,v in zip(te,pred))
        print('completed',seed,fold,flush=True)
    p=pd.DataFrame(rows);p.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(members).to_csv(OUT/'fold_membership.csv',index=False)
    p['error']=abs(p.observed-p.prediction)
    loss=p.groupby(['model','mode','group']).error.mean().unstack('mode')
    result=[]
    for model,g in loss.groupby(level='model'):
      for mode,base in [('composition','median'),('geometry','composition'),('scalars','geometry'),('rsf','geometry'),('noise3','geometry')]:
        v=(g[base]-g[mode]).to_numpy();rng=np.random.default_rng(88001)
        boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
        result.append({'model':model,'mode':mode,'baseline':base,'group_MAE_eV':g[mode].mean(),'baseline_MAE_eV':g[base].mean(),'gain_eV':v.mean(),'lo95':np.quantile(boot,.025),'hi95':np.quantile(boot,.975),'widened_lo':np.quantile(boot,.025/15),'widened_hi':np.quantile(boot,1-.025/15)})
    met=pd.DataFrame(result);met.to_csv(OUT/'metrics.csv',index=False)
    summary={'records':len(d),'compositions':d.composition_key.nunique(),'groups':d.leakage_group_id.nunique(),'missing_excluded':int((~keep).sum()),'fits':675,'predictions_sha256':hashlib.sha256((OUT/'predictions.csv').read_bytes()).hexdigest()}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(summary);print(met.to_string(index=False))

if __name__=='__main__':main()
