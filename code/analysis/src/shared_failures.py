"""Nested, grouped exploration of shared prediction failures.

Outer held-out labels are never used to train the residual/failure forecasters.
All claims remain exploratory; shared errors alone do not establish physics.
"""
from pathlib import Path
import json,hashlib,platform,time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from .common import ROOT
from .factor_mining import build_factors,cell_formula_gap,FACTORS
from .unify_datasets import ELEMENTS

OUT=ROOT/'experiments/shared_failure_v1'
from .fold_archive import restore as _restore_folds
_restore_folds(OUT/'folds')  # per-fold files are zipped (src/fold_archive.py)
MODELS=['Ridge','SVR_RBF','RandomForest','HistGB']
SEEDS=[17,42,2026]
THRESHOLD=1.
BOOT=5000
PHYSICAL=list(FACTORS)+['partial_occupancy_row_fraction_proxy']
META_CAT=['dataset','chemistry_class']
META_NUM=['p_Ridge','p_SVR_RBF','p_RandomForest','p_HistGB','p_median','p_std',
          'nearest_composition_L1','unseen_element_atomic_fraction','pred_relative_to_train_median',
          'T_known','T_offset_K','has_valid_cell','has_reliable_occupancy','has_cif','is_close_cif']

def transform(numeric,categorical=()):
    specs=[('numeric',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()),list(numeric))]
    if categorical:specs.append(('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),list(categorical)))
    return ColumnTransformer(specs,sparse_threshold=0)

def base_model(name,numeric,categorical,seed):
    if name=='Ridge':model=Ridge(alpha=10.)
    elif name=='SVR_RBF':model=SVR(C=10.,epsilon=.15,gamma='scale',kernel='rbf')
    elif name=='RandomForest':model=RandomForestRegressor(n_estimators=96,min_samples_leaf=4,max_features=1.,random_state=seed,n_jobs=1)
    else:model=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=15,
                                            learning_rate=.05,l2_regularization=10.,early_stopping=False,random_state=seed)
    return make_pipeline(transform(numeric,categorical),model)

def consensus(y,pred,threshold=THRESHOLD):
    errors=np.asarray(y)[:,None]-pred
    return np.where(errors.min(axis=1)>threshold,1,np.where(errors.max(axis=1)<-threshold,-1,0))

def prepare_data():
    source=ROOT/'data/processed/unified/reported_rt_candidates.csv'
    d=pd.read_csv(source,keep_default_na=False)
    f=build_factors(d)
    f=f.drop(columns=['n_elements','negative_control_noise'])
    d=d.merge(f,on='record_id',validate='one_to_one')
    d['cell_formula_gap']=[cell_formula_gap(r) for r in d.itertuples()]
    d['has_valid_cell']=d.cell_formula_gap.le(.005)&d.volume_per_nominal_atom_A3.notna()&d.nominal_Li_number_density_A3_inv.notna()
    for col in ['volume_per_nominal_atom_A3','nominal_Li_number_density_A3_inv']:d.loc[~d.has_valid_cell,col]=np.nan
    d['T_known']=d.measurement_temperature_K.ne('').astype(float)
    d['T_offset_K']=pd.to_numeric(d.measurement_temperature_K,errors='coerce').fillna(298.15)-298.15
    d['has_cif']=d.cif_path.ne('').astype(float)
    d['is_close_cif']=d.cif_match_status.eq('close_composition_match').astype(float)
    d['space_group_category']=d.space_group_number.map(lambda x:str(int(float(x))) if x!='' else 'unknown')
    old=pd.read_csv(ROOT/'data/processed/cleaned_dataset.csv',keep_default_na=False).set_index('ID')
    occ=[]
    for r in d.itertuples():
        value=np.nan
        if r.dataset=='obelix' and r.cif_path and r.cif_match_status!='close_composition_match':
            o=old.loc[r.source_record_id]
            if str(o.invalid_occupancy).lower()=='false' and o.partial_row_fraction!='':value=float(o.partial_row_fraction)
        occ.append(value)
    d['partial_occupancy_row_fraction_proxy']=occ
    d['has_reliable_occupancy']=d.partial_occupancy_row_fraction_proxy.notna().astype(float)
    noise=np.random.default_rng(99117).normal(size=(len(d),len(PHYSICAL)))
    for j in range(noise.shape[1]):d[f'noise_{j}']=noise[:,j]
    # Used ONLY for retrospective quality sensitivity, never as a predictor.
    links=pd.read_csv(ROOT/'data/processed/unified/cross_source_links.csv')
    ids=set(d.record_id)
    bad=links[(links.record_id_a.isin(ids))&(links.record_id_b.isin(ids))&links.abs_delta_log10_sigma.gt(1)]
    flagged=set(bad.record_id_a)|set(bad.record_id_b)
    d['retrospective_cross_source_discrepancy']=d.record_id.isin(flagged)
    return d,source

def check_split(d,tr,te):
    a,b=d.iloc[tr],d.iloc[te]
    assert not(set(a.composition_key)&set(b.composition_key))
    da={x for v in a.doi_normalized for x in v.split(';') if x};db={x for v in b.doi_normalized for x in v.split(';') if x}
    assert not(da&db)

def base_predictions(d,y,tr,te,numeric,categorical,seed):
    preds=[]
    for name in MODELS:
        model=base_model(name,numeric,categorical,seed)
        model.fit(d.iloc[tr],y[tr]);preds.append(model.predict(d.iloc[te]))
    return np.column_stack(preds)

def meta_features(d,y,tr,te,pred,element_cols):
    q=d.iloc[te][META_CAT+['T_known','T_offset_K','has_valid_cell','has_reliable_occupancy','has_cif','is_close_cif']+PHYSICAL+[f'noise_{j}' for j in range(len(PHYSICAL))]].copy()
    q.index=np.arange(len(q))
    for j,name in enumerate(MODELS):q['p_'+name]=pred[:,j]
    q['p_median']=np.median(pred,axis=1);q['p_std']=np.std(pred,axis=1)
    a=d.iloc[tr][element_cols].to_numpy(float);b=d.iloc[te][element_cols].to_numpy(float)
    nn=NearestNeighbors(n_neighbors=1,metric='manhattan',n_jobs=1).fit(a)
    q['nearest_composition_L1']=nn.kneighbors(b,return_distance=True)[0][:,0]
    unseen=~np.any(a>0,axis=0)
    q['unseen_element_atomic_fraction']=b[:,unseen].sum(axis=1)
    q['pred_relative_to_train_median']=q.p_median-float(np.median(y[tr]))
    return q

def meta_regressor(numeric,seed):
    model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=80,max_leaf_nodes=7,max_depth=3,
                                        min_samples_leaf=25,l2_regularization=10.,learning_rate=.05,
                                        early_stopping=False,random_state=seed)
    return make_pipeline(transform(numeric,META_CAT),model)

def meta_classifier(numeric):
    return make_pipeline(transform(numeric,META_CAT),LogisticRegression(C=1.,class_weight='balanced',max_iter=2000))

def run_panel(d,panel,seed,element_cols,permuted=False,custom_splits=None):
    name='composition_target_permuted_control' if permuted else panel
    dest=OUT/'folds';dest.mkdir(exist_ok=True)
    y=d.log10_sigma_S_cm.to_numpy(float)
    if permuted:y=np.random.default_rng(71001).permutation(y)
    numeric=element_cols.copy();cat=[]
    if panel=='composition_cell':numeric+=['volume_per_nominal_atom_A3','nominal_Li_number_density_A3_inv'];cat=['space_group_category']
    outer=GroupKFold(n_splits=5,shuffle=True,random_state=seed)
    splits=custom_splits if custom_splits is not None else outer.split(d,groups=d.leakage_group_id)
    for fold,(tr,te) in enumerate(splits):
        stem=f'{name}_seed{seed}_fold{fold}'
        if (dest/(stem+'_complete.json')).exists() and (dest/(stem+'_inner_targets.csv')).exists():
            print('resume',stem,flush=True);continue
        start=time.monotonic();check_split(d,tr,te)
        pred=base_predictions(d,y,tr,te,numeric,cat,seed+fold)
        meta_test=meta_features(d,y,tr,te,pred,element_cols)
        train=d.iloc[tr].reset_index(drop=True);ty=y[tr]
        inner=GroupKFold(n_splits=3,shuffle=True,random_state=seed+100+fold)
        inner_pred=np.empty((len(tr),len(MODELS)));meta_train=None;inner_members=np.full(len(tr),-1)
        for infold,(itr,ival) in enumerate(inner.split(train,groups=train.leakage_group_id)):
            check_split(train,itr,ival)
            ip=base_predictions(train,ty,itr,ival,numeric,cat,seed+1000+fold*3+infold)
            inner_pred[ival]=ip;inner_members[ival]=infold
            features=meta_features(train,ty,itr,ival,ip,element_cols)
            features.index=ival
            if meta_train is None:meta_train=features
            else:meta_train=pd.concat([meta_train,features])
        meta_train=meta_train.sort_index()
        assert np.array_equal(meta_train.index.to_numpy(),np.arange(len(tr))) and np.all(inner_members>=0)
        residual=ty-np.median(inner_pred,axis=1)
        bad=(consensus(ty,inner_pred)!=0).astype(int)
        training_audit=meta_train.copy()
        training_audit.insert(0,'record_id',train.record_id.to_numpy())
        training_audit.insert(1,'leakage_group_id',train.leakage_group_id.to_numpy())
        training_audit['inner_validation_fold']=inner_members
        training_audit['observed_training_label']=ty
        training_audit['inner_OOF_residual_target']=residual
        training_audit['inner_OOF_shared_failure_target']=bad
        training_audit.to_csv(dest/(stem+'_inner_targets.csv'),index=False)
        truth_residual=y[te]-np.median(pred,axis=1)
        truth_bad=(consensus(y[te],pred)!=0).astype(int)
        meta_rows=[]
        modes={'controls':META_NUM,'controls_physical':META_NUM+PHYSICAL,
               'controls_noise':META_NUM+[f'noise_{j}' for j in range(len(PHYSICAL))]}
        for mode,columns in modes.items():
            reg=meta_regressor(columns,seed+fold);reg.fit(meta_train,residual)
            correction=reg.predict(meta_test)
            if len(np.unique(bad))==2:
                clf=meta_classifier(columns);clf.fit(meta_train,bad);prob=clf.predict_proba(meta_test)[:,1]
            else:prob=np.full(len(te),float(bad.mean()))
            for j,k in enumerate(te):
                meta_rows.append({'panel':name,'seed':seed,'outer_fold':fold,'record_id':d.at[k,'record_id'],
                    'leakage_group_id':d.at[k,'leakage_group_id'],'mode':mode,'observed':y[k],
                    'base_ensemble_prediction':np.median(pred[j]),'true_ensemble_residual':truth_residual[j],
                    'predicted_residual':correction[j],'corrected_prediction':np.median(pred[j])+correction[j],
                    'true_shared_failure':truth_bad[j],'predicted_failure_probability':prob[j],
                    'nearest_composition_L1':meta_test.at[j,'nearest_composition_L1'],
                    'base_model_disagreement':meta_test.at[j,'p_std']})
        prediction_rows=[]
        for j,k in enumerate(te):
            for m,model in enumerate(MODELS):
                prediction_rows.append({'panel':name,'seed':seed,'outer_fold':fold,'record_id':d.at[k,'record_id'],
                    'leakage_group_id':d.at[k,'leakage_group_id'],'model':model,'observed':y[k],
                    'predicted':pred[j,m],'residual':y[k]-pred[j,m],
                    'train_size':len(tr),'test_size':len(te),'train_target_median':float(np.median(y[tr]))})
        membership=[]
        for j,k in enumerate(tr):membership.append({'record_id':d.at[k,'record_id'],'role':'outer_train','inner_validation_fold':int(inner_members[j])})
        for k in te:membership.append({'record_id':d.at[k,'record_id'],'role':'outer_test','inner_validation_fold':-1})
        pd.DataFrame(prediction_rows).to_csv(dest/(stem+'_predictions.csv'),index=False)
        pd.DataFrame(meta_rows).to_csv(dest/(stem+'_meta.csv'),index=False)
        pd.DataFrame(membership).to_csv(dest/(stem+'_membership.csv'),index=False)
        (dest/(stem+'_complete.json')).write_text(json.dumps({'panel':name,'seed':seed,'fold':fold,
             'n_train':len(tr),'n_test':len(te),'inner_groups':3,'outer_composition_overlap':0,'outer_doi_overlap':0,
             'residual_training_labels':'inner OOF only; no outer test observations',
             'elapsed_seconds':time.monotonic()-start},indent=2))
        print(stem,'train',len(tr),'test',len(te),'seconds',round(time.monotonic()-start,1),flush=True)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    d,source=prepare_data()
    elements=['fraction_'+e for e in sorted(ELEMENTS)]
    protocol={'version':'1.0','date':'2026-11-05','input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
      'input_records':len(d),'cell_records':int(d.has_valid_cell.sum()),'models':MODELS,'seeds':SEEDS,
      'outer_cv':'5-fold GroupKFold(shuffle=True), jointly purging composition and any DOI through pre-existing groups',
      'inner_cv':'3-fold grouped cross-fitting within each outer training set to create residual/failure training labels',
      'threshold_dex':THRESHOLD,'consensus_definition':'all four models err >1dex in the same direction; stable cases must repeat over all three seeds',
      'sign_convention':'observed minus predicted; positive = underprediction',
      'primary_question':'Can physical candidate descriptors predict errors on outer-unseen groups beyond calibration, coverage and observed source/temperature controls?',
      'primary_endpoints':['cluster-equal MAE gain controls_physical vs controls','shared-failure AUROC and AP gain over controls'],
      'physical_features':PHYSICAL,'meta_controls':META_NUM+META_CAT,
      'random_feature_control':f'{len(PHYSICAL)} independent Gaussian variables',
      'permuted_target_control':'row-permuted y, refit full nested pipeline at seed17 on composition panel; diagnostic only, not a valid cluster-exchangeable significance test',
      'base_models':{'Ridge':{'alpha':10},'SVR_RBF':{'C':10,'epsilon':.15,'gamma':'scale'},
                     'RandomForest':{'trees':96,'leaf':4,'max_features':1,'n_jobs':1},
                     'HistGB':{'iterations':120,'leaf_nodes':15,'min_leaf':15,'l2':10,'learning_rate':.05,'early_stopping':False}},
      'residual_regressor':{'model':'HistGB absolute loss','iterations':80,'max_leaf_nodes':7,'depth':3,'min_leaf':25,'l2':10,'early_stopping':False},
      'failure_classifier':{'model':'balanced logistic','C':1,'max_iter':2000},
      'uncertainty':'conditional cluster bootstrap; descriptive, no post-selection or universal-law significance claim',
      'limitations':['All original labels previously available for exploration; no pristine external confirmation set',
                     'Most temperature, bulk/total and processing metadata incomplete',
                     'Four models share input information and training labels; residual correlation is not independent evidence',
                     'Cell metadata is not a complete atomic structure or a transport network',
                     'Partial-occupancy row fraction is a CIF proxy, not thermodynamic disorder entropy',
                     'Composition-derived variables add no independent information beyond composition',
                     'Inner training sets are smaller than outer training sets; residual transfer may have learning-curve shift'],
      'hypotheses':[{'id':'SF1','claim':'Same-direction failures recur across four algorithms and three group partitions','status':'exploratory diagnostic'},
                    {'id':'SF2','claim':'Novelty and model consensus predict failures without post-outcome labels','status':'prospective internal test'},
                    {'id':'SF3','claim':'Physical proxies add residual predictability beyond source/temperature/coverage controls','status':'primary prospective internal test'},
                    {'id':'SF4','claim':'Adding cell metadata eliminates common failure patterns','status':'matched-subset comparison, not an atomic-structure sufficiency test'}],
      'environment':{'python':platform.python_version(),'pandas':pd.__version__}}
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():
        old=json.loads(protocol_path.read_text())
        if old!=protocol:raise RuntimeError('Protocol or input changed: use a new output version rather than mixing cached folds')
    else:protocol_path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    d.to_csv(OUT/'analysis_input_and_features.csv',index=False)
    with threadpool_limits(limits=1):
        for panel,q in [('composition',d),('composition_cell',d[d.has_valid_cell])]:
            q=q.reset_index(drop=True)
            for seed in SEEDS:run_panel(q,panel,seed,elements)
        run_panel(d.reset_index(drop=True),'composition',17,elements,permuted=True)
    print('All outer folds complete.',flush=True)

if __name__=='__main__':run()
