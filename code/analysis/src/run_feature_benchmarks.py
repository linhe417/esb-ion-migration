"""Frozen RF/XGBoost baselines and matched structure/SOAP ablations; development only."""
from pathlib import Path
import ctypes, hashlib, importlib.metadata, json, os, platform, resource, time
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from .common import ROOT
from .factor_mining import build_factors, cell_formula_gap
from .crystal_pilot import FEATURES as CRYSTAL_FEATURES

OUT=ROOT/'experiments/feature_study_v1'
DATA=ROOT/'data/processed/feature_study_v1'
MODELS=['median','Ridge','RF','XGBoost']

class FoldPCA(BaseEstimator,TransformerMixin):
    def __init__(self,max_components=16):self.max_components=max_components
    def fit(self,x,y=None):
        x=np.asarray(x);self.fit_samples_=len(x)
        self.n_components_=min(self.max_components,len(x)-1,x.shape[1])
        if self.n_components_<1:raise ValueError('Need at least two training records')
        self.pca_=PCA(n_components=self.n_components_,svd_solver='full').fit(x)
        return self
    def transform(self,x):return self.pca_.transform(x)

def load_xgboost():
    # Reuse the official Torch wheel's OpenMP library; no system-wide installation.
    omp=ROOT/'experiments/mlip_venv/lib/python3.12/site-packages/torch/lib/libomp.dylib'
    if platform.system()=='Darwin' and omp.exists():ctypes.CDLL(str(omp),mode=ctypes.RTLD_GLOBAL)
    from xgboost import XGBRegressor
    return XGBRegressor

def estimator(name,seed,small,protocol):
    if name=='median':return DummyRegressor(strategy='median')
    if name=='Ridge':return Ridge(alpha=10.)
    params=protocol['large_models'][name].copy();params['random_state']=seed
    if name=='RF':
        if small:params.update(min_samples_leaf=1,max_depth=3)
        return RandomForestRegressor(**params)
    if small:params.update(n_estimators=64,max_depth=2,min_child_weight=1)
    return load_xgboost()(**params,objective='reg:squarederror',verbosity=0)

def preprocess(numeric,categorical,soap):
    parts=[('numeric',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()),numeric)]
    if categorical:parts.append(('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical))
    if soap:parts.append(('soap',make_pipeline(StandardScaler(),FoldPCA()),soap))
    return ColumnTransformer(parts,sparse_threshold=0)

def assert_split(d,train,test):
    a,b=d.iloc[train],d.iloc[test]
    if set(a.composition_id)&set(b.composition_id):raise RuntimeError('Composition leakage')
    da={s for x in a.doi_normalized for s in str(x).split(';') if s}
    db={s for x in b.doi_normalized for s in str(x).split(';') if s}
    if da&db:raise RuntimeError('DOI leakage')

def enrich(d):
    factors=build_factors(d)
    cols=['record_id']+[c for c in factors if c.startswith('fraction_')]+['volume_per_nominal_atom_A3','nominal_Li_number_density_A3_inv']
    d=d.merge(factors[cols],on='record_id',validate='one_to_one')
    d['cell_formula_gap']=[cell_formula_gap(r) for r in d.itertuples()]
    d['valid_cell']=d.cell_formula_gap.le(.005)&d.volume_per_nominal_atom_A3.notna()&d.nominal_Li_number_density_A3_inv.notna()
    d['SG_category']=d.space_group_number.map(lambda x:str(int(float(x))) if str(x) not in ['','nan'] else 'unknown')
    return d

def main():
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((OUT/'protocol.json').read_text())
    legacy=enrich(pd.read_csv(DATA/'legacy_rt_development.csv',keep_default_na=False))
    clean=enrich(pd.read_csv(DATA/'qualityscreened_rt_development.csv',keep_default_na=False))
    cell=clean[clean.valid_cell].copy().reset_index(drop=True)
    clean[['record_id','valid_cell','cell_formula_gap']].to_csv(DATA/'cell_eligibility.csv',index=False)
    elements=[c for c in clean if c.startswith('fraction_')]
    core=pd.read_csv(ROOT/'data/processed/crystal_pilot/material_catalog.csv')
    core=core[core.in_pilot_ml.eq(True)].copy()
    master=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False)
    pilot=enrich(master[master.record_id.isin(core.record_id)].copy())
    rename={'sigma_pilot_S_cm':'pilot_sigma','log10_sigma_pilot':'pilot_log10'}
    pilot=pilot.merge(core[['record_id','sigma_pilot_S_cm','log10_sigma_pilot']+CRYSTAL_FEATURES].rename(columns=rename),on='record_id',validate='one_to_one')
    pilot['log10_sigma_S_cm']=pilot.pilot_log10
    with np.load(DATA/'SOAP_features.npz',allow_pickle=False) as f:
        soap_cols=[f'SOAP_{j:04d}' for j in range(f['mean'].shape[1])]
        sf=pd.DataFrame(f['mean'],columns=soap_cols);sf.insert(0,'record_id',f['record_ids'])
    pilot=pilot.merge(sf,on='record_id',validate='one_to_one').reset_index(drop=True)
    panels=[('legacy_RT_composition',legacy,{'composition':(elements,[],[])},False),
            ('qualityscreened_RT_composition',clean,{'composition':(elements,[],[])},False),
            ('matched_cell',cell,{'composition':(elements,[],[]),
                                'composition_cell':(elements+['volume_per_nominal_atom_A3','nominal_Li_number_density_A3_inv'],['SG_category'],[])},False),
            ('SOAP_pilot',pilot,{'composition':(elements,[],[]),
                              'composition_structure':(elements+CRYSTAL_FEATURES,[],[]),
                              'composition_structure_SOAP':(elements+CRYSTAL_FEATURES,[],soap_cols)},True)]
    manifest={'status':'development_internal_validation_not_external','panels':[],
        'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','xgboost','dscribe','ase']},
        'protocol_sha256':hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
        'SOAP_sha256':hashlib.sha256((DATA/'SOAP_features.npz').read_bytes()).hexdigest(),
        'sample_weighting':'uniform source records; group-macro evaluation also reported; source duplicates not claimed independent',
        'hyperparameter_search':False}
    predictions=[];members=[];fits=[]
    with threadpool_limits(limits=1):
        for panel,d,reps,small in panels:
            d=d.reset_index(drop=True);y=d.log10_sigma_S_cm.to_numpy(float)
            manifest['panels'].append({'panel':panel,'records':len(d),'compositions':int(d.composition_id.nunique()),
                'leakage_groups':int(d.leakage_group_id.nunique()),'representations':list(reps)})
            for seed in protocol['seeds']:
                splitter=LeaveOneGroupOut() if small else GroupKFold(n_splits=5,shuffle=True,random_state=seed)
                for fold,(tr,te) in enumerate(splitter.split(d,groups=d.leakage_group_id)):
                    assert_split(d,tr,te)
                    for role,indices in [('train',tr),('test',te)]:
                        members.extend({'panel':panel,'seed':seed,'fold':fold,'role':role,'record_id':d.iloc[i].record_id,
                                        'composition_id':d.iloc[i].composition_id,'doi':d.iloc[i].doi_normalized,
                                        'leakage_group_id':d.iloc[i].leakage_group_id} for i in indices)
                    for representation,(num,cat,soap) in reps.items():
                        for modelname in MODELS:
                            tick=time.monotonic();model=estimator(modelname,seed+fold,small,protocol)
                            if modelname=='median':
                                model.fit(np.zeros((len(tr),1)),y[tr]);p=model.predict(np.zeros((len(te),1)))
                                pca_count=0;pca_n=0
                            else:
                                model=Pipeline([('transform',preprocess(num,cat,soap)),('regressor',model)])
                                model.fit(d.iloc[tr],y[tr]);p=model.predict(d.iloc[te])
                                pca_count=0;pca_n=0
                                if soap:
                                    pc=model.named_steps['transform'].named_transformers_['soap'].named_steps['foldpca']
                                    pca_count=pc.n_components_;pca_n=pc.fit_samples_
                            if not np.isfinite(p).all():raise RuntimeError('Nonfinite prediction')
                            fits.append({'panel':panel,'seed':seed,'fold':fold,'representation':representation,'model':modelname,
                                'train_rows':len(tr),'test_rows':len(te),'SOAP_PCA_components':pca_count,
                                'SOAP_PCA_fit_rows':pca_n,'wall_seconds':time.monotonic()-tick})
                            for i,value in zip(te,p):
                                r=d.iloc[i]
                                predictions.append({'panel':panel,'seed':seed,'fold':fold,'representation':representation,'model':modelname,
                                    'record_id':r.record_id,'composition_id':r.composition_id,'doi':r.doi_normalized,
                                    'leakage_group_id':r.leakage_group_id,'observed':float(y[i]),'predicted':float(value),
                                    'error_dex':float(value-y[i]),'dataset':r.dataset,'chemistry_class':r.chemistry_class})
                    print(panel,'seed',seed,'fold',fold,'completed',flush=True)
    pred=pd.DataFrame(predictions);pred.to_csv(OUT/'OOF_predictions.csv',index=False)
    pd.DataFrame(members).to_csv(OUT/'fold_membership.csv',index=False)
    pd.DataFrame(fits).to_csv(OUT/'fit_audit.csv',index=False)
    metrics=[]
    for keys,q in pred.groupby(['panel','representation','model','seed']):
        errors=q.assign(absolute_error=q.error_dex.abs())
        metrics.append(dict(zip(['panel','representation','model','seed'],keys))|{
            'records':len(q),'MAE_dex':float(errors.absolute_error.mean()),
            'group_macro_MAE_dex':float(errors.groupby('leakage_group_id').absolute_error.mean().mean()),
            'composition_macro_MAE_dex':float(errors.groupby('composition_id').absolute_error.mean().mean()),
            'RMSE_dex':float(np.sqrt(np.mean(q.error_dex**2)))})
    met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics_by_seed.csv',index=False)
    avg=met.groupby(['panel','representation','model'],as_index=False)[['records','MAE_dex','group_macro_MAE_dex','composition_macro_MAE_dex','RMSE_dex']].mean()
    avg.to_csv(OUT/'metrics_mean.csv',index=False)
    comparisons=[]
    def paired(panel,base_rep,plus_rep,base_model,plus_model,label):
        a=pred[(pred.panel==panel)&(pred.representation==base_rep)&(pred.model==base_model)]
        b=pred[(pred.panel==panel)&(pred.representation==plus_rep)&(pred.model==plus_model)]
        keys=['seed','record_id','leakage_group_id']
        z=a[keys+['error_dex']].merge(b[keys+['error_dex']],on=keys,suffixes=('_base','_plus'),validate='one_to_one')
        gain=z.error_dex_base.abs()-z.error_dex_plus.abs()
        g=z.assign(gain=gain).groupby('leakage_group_id').gain.mean().to_numpy()
        rng=np.random.default_rng(91202);bs=g[rng.integers(0,len(g),size=(3000,len(g)))].mean(axis=1)
        comparisons.append({'comparison':label,'panel':panel,'groups':len(g),'paired_record_seed_predictions':len(z),
            'row_MAE_gain_dex':float(gain.mean()),'group_macro_gain_dex':float(g.mean()),
            'conditional_group_bootstrap_lo95':float(np.quantile(bs,.025)),
            'conditional_group_bootstrap_hi95':float(np.quantile(bs,.975)),
            'uncertainty_scope':'conditional exploratory, shared training folds and prior data exposure; not confirmation'})
    for panel in ['legacy_RT_composition','qualityscreened_RT_composition']:
        paired(panel,'composition','composition','RF','XGBoost','XGBoost_minus_RF_improvement')
    for name in ['Ridge','RF','XGBoost']:
        paired('matched_cell','composition','composition_cell',name,name,'cell_increment_'+name)
        paired('SOAP_pilot','composition_structure','composition_structure_SOAP',name,name,'SOAP_increment_'+name)
    pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False)
    # Diagnostic shared errors; common observed targets induce dependence, not a mechanism test.
    shared=[]
    subset=pred[(pred.panel=='qualityscreened_RT_composition')&(pred.model.ne('median'))]
    for rid,q in subset.groupby('record_id'):
        if len(q)!=9:raise RuntimeError('Need 3 models x 3 seeds per shared-error case')
        sign=1 if q.error_dex.min()>1 else -1 if q.error_dex.max() < -1 else 0
        if sign:
            row=clean.loc[clean.record_id.eq(rid)].iloc[0]
            shared.append({'record_id':rid,'formula':row.formula_raw,'composition_id':row.composition_id,
                'doi':row.doi_normalized,'leakage_group_id':row.leakage_group_id,
                'direction':'overprediction' if sign>0 else 'underprediction',
                'minimum_absolute_error_dex':float(q.error_dex.abs().min()),
                'observed_log10_sigma':float(q.observed.iloc[0]),'causal_or_novelty_inference':False})
    pd.DataFrame(shared,columns=['record_id','formula','composition_id','doi','leakage_group_id','direction','minimum_absolute_error_dex','observed_log10_sigma','causal_or_novelty_inference']).to_csv(OUT/'shared_error_development_cases.csv',index=False)
    manifest.update({'completed':True,'wall_seconds':time.monotonic()-start,
        'peak_resident_memory_MiB_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        'fits':len(fits),'OOF_predictions':len(pred),'shared_error_diagnostic_records':len(shared)})
    (OUT/'run_summary.json').write_text(json.dumps(manifest,indent=2))
    print(avg.to_string(index=False));print('fits',len(fits),'seconds',round(manifest['wall_seconds'],1),flush=True)

if __name__=='__main__':main()
