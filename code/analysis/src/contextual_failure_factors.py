"""Round2: lattice/chemical-neighbour mismatch factors, with nested references.

No novelty claim. Bravais translations are not ionic migration pathways.
"""
from pathlib import Path
import json,math,itertools,hashlib,os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .common import ROOT
from .shared_failures import prepare_data,OUT as PRIOR,PHYSICAL,META_NUM,meta_regressor,meta_classifier

OUT=ROOT/'experiments/contextual_factors_v2'
FACTORS=['successive_minima_log_ratio','short_translation_volume_ratio','Li_spacing_over_short_translation',
         'chemical_reference_log_volume_shift','chemical_reference_log_Li_density_shift',
         'chemical_reference_log_shape_shift','chemical_structural_neighbour_discordance',
         'chemical_neighbour_structural_excess']
GEOM=['log_volume_per_atom','log_Li_density','successive_minima_log_ratio','log_short_translation_ratio']
K=5

def cell_basis(row):
    a,b,c=[float(getattr(row,'lattice_'+v+'_A')) for v in 'abc']
    alpha,beta,gamma=[math.radians(float(getattr(row,'lattice_'+v+'_deg'))) for v in ['alpha','beta','gamma']]
    x=c*math.cos(beta);y=c*(math.cos(alpha)-math.cos(beta)*math.cos(gamma))/math.sin(gamma)
    z2=c*c-x*x-y*y
    if z2<=0:raise ValueError('invalid cell metric')
    return np.array([[a,0,0],[b*math.cos(gamma),b*math.sin(gamma),0],[x,y,math.sqrt(z2)]])

def centering(row):
    first=str(row.space_group_raw).strip()[:1]
    shifts={'P':[[0,0,0]],'I':[[0,0,0],[.5,.5,.5]],
            'F':[[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]],
            'A':[[0,0,0],[0,.5,.5]],'B':[[0,0,0],[.5,0,.5]],'C':[[0,0,0],[.5,.5,0]]}
    if first=='R':
        angles=[float(getattr(row,'lattice_'+v+'_deg')) for v in ['alpha','beta','gamma']]
        if np.allclose(angles,[90,90,120],atol=.2):return np.array([[0,0,0],[2/3,1/3,1/3],[1/3,2/3,2/3]])
        if max(angles)-min(angles)<.2:return np.zeros((1,3))
        raise ValueError('unresolved rhombohedral setting')
    if first not in shifts:raise ValueError('unresolved centering')
    return np.array(shifts[first],dtype=float)

def successive_minima(basis,shifts,radius):
    ints=np.array(list(itertools.product(range(-radius,radius+1),repeat=3)),dtype=float)
    frac=np.concatenate([ints+s for s in shifts])
    vec=frac@basis;norm=np.linalg.norm(vec,axis=1)
    order=np.argsort(norm);chosen=[];values=[]
    for j in order:
        if norm[j]<1e-9:continue
        q=vec[j]/norm[j]
        if not chosen or np.linalg.matrix_rank(np.vstack(chosen+[q]),tol=1e-8)>len(chosen):
            chosen.append(q);values.append(norm[j])
        if len(chosen)==3:break
    if len(values)!=3:raise ValueError('rank deficient lattice')
    return np.array(values)

def lattice_features(row):
    b=cell_basis(row);shifts=centering(row)
    lo=successive_minima(b,shifts,3);hi=successive_minima(b,shifts,5)
    if not np.allclose(lo,hi,rtol=1e-8,atol=1e-8):raise ValueError('finite-search convergence failed')
    vp=abs(np.linalg.det(b))/len(shifts)
    l1,l2,l3=hi
    return {'successive_minima_log_ratio':math.log(l3/l1),
            'short_translation_volume_ratio':l1/vp**(1/3),
            'Li_spacing_over_short_translation':float(row.nominal_Li_number_density_A3_inv)**(-1/3)/l1,
            'log_short_translation_ratio':math.log(l1/vp**(1/3)),
            'shortest_translation_A':l1,'third_minimum_translation_A':l3,
            'centering_multiplicity':len(shifts),'radius3_vs5_converged':True}

def geometry_table(d):
    rows=[]
    for row in d.itertuples():
        try:
            g=lattice_features(row);g['shape_status']='parsed_converged'
        except (ValueError,ZeroDivisionError,np.linalg.LinAlgError) as e:
            g={c:np.nan for c in FACTORS[:3]+['log_short_translation_ratio','shortest_translation_A','third_minimum_translation_A','centering_multiplicity']}
            g.update(shape_status=str(e),radius3_vs5_converged=False)
        rows.append({'record_id':row.record_id,'composition_id':row.composition_id,
                     'log_volume_per_atom':math.log(float(row.volume_per_nominal_atom_A3)),
                     'log_Li_density':math.log(float(row.nominal_Li_number_density_A3_inv)),**g})
    return pd.DataFrame(rows).set_index('record_id')

def contextual_features(data,geometry,reference_ids,query_ids):
    """Only reference rows are used for aggregation, scaling and neighbours."""
    ref=data.loc[list(reference_ids)]
    query=data.loc[list(query_ids)]
    assert not(set(ref.composition_id)&set(query.composition_id))
    ref_doi={x for v in ref.doi_normalized for x in str(v).split(';') if x}
    query_doi={x for v in query.doi_normalized for x in str(v).split(';') if x}
    assert not(ref_doi&query_doi)
    element_cols=[c for c in data.columns if c.startswith('fraction_')]
    r=ref[element_cols].join(geometry[GEOM],how='left')
    r['composition_id']=ref.composition_id
    r=r.groupby('composition_id',sort=True).median()
    r=r.dropna(subset=GEOM)
    if len(r)<K:raise ValueError('insufficient geometry reference compositions')
    chem=r[element_cols].to_numpy(float);s=r[GEOM].to_numpy(float)
    med=np.median(s,axis=0);scale=np.quantile(s,.75,axis=0)-np.quantile(s,.25,axis=0)
    scale=np.where(scale>1e-8,scale,1.)
    s=(s-med)/scale
    rows=[]
    for rid,row in query.iterrows():
        own=geometry.loc[rid]
        result={k:float(own[k]) for k in FACTORS[:3]}
        result['has_new_lattice_shape']=float(own.shape_status=='parsed_converged')
        values=own[GEOM].to_numpy(float)
        if not np.isfinite(values).all():
            result.update({k:np.nan for k in FACTORS[3:]})
        else:
            dc=np.abs(chem-row[element_cols].to_numpy(float)).sum(axis=1)
            ds=np.linalg.norm(s-(values-med)/scale,axis=1)
            ci=np.argsort(dc,kind='stable')[:K];si=np.argsort(ds,kind='stable')[:K]
            weights=1/(dc[ci]+.02);weights/=weights.sum()
            expected=(r.iloc[ci][GEOM].to_numpy(float)*weights[:,None]).sum(axis=0)
            result.update(chemical_reference_log_volume_shift=values[0]-expected[0],
                          chemical_reference_log_Li_density_shift=values[1]-expected[1],
                          chemical_reference_log_shape_shift=values[2]-expected[2],
                          chemical_structural_neighbour_discordance=1-len(set(ci)&set(si))/K,
                          chemical_neighbour_structural_excess=max(0.,float(ds[ci].mean()-ds[si].mean())))
        rows.append({'record_id':rid,'reference_compositions':len(r),**result})
    return pd.DataFrame(rows).set_index('record_id')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data,source=prepare_data();data=data[data.has_valid_cell].reset_index(drop=True)
    protocol={'date':'2026-11-06','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
       'factors':FACTORS,'records':len(data),'panels':['composition_cell','composition_matched_cell'],'seeds':[17,42,2026],
       'primary':'Eight-factor bundle vs previous physical/control residual forecaster on exactly the same outer rows',
       'secondary':'Individual factors; multiplicity widened conditional bootstrap intervals, exploratory only',
       'reference':'Five distinct training compositions, median geometry per composition; chemical L1; structural Euclidean scaled by training IQR',
       'chemical_weights':'1/(L1+0.02), normalized','outer_test_labels_used_in_factor_construction':False,
       'inner_rows_reference':'Other inner folds of same outer training set only',
       'lattice':'Space-group centering-aware shortest independent translation minima; integer radius3 and5 convergence check',
       'limits':['Translation minima are not Li migration paths or diffusion anisotropy.',
                 'Lattice shapes do not uniquely identify phases or complete local structures.',
                 'Neighbour factors are training-context diagnostics, not intrinsic constitutive laws.',
                 'No novel-publication claim; related descriptors and discrepancy concepts may already exist.',
                 'No pristine external confirmation set; this is a new exploratory round after earlier outcomes.'],
       'fixed_models':'Reuse v1 inner OOF targets; HistGB absolute error80 iterations, logistic balanced C1; no tuning',
       'noise_control':'Eight frozen Gaussian variables per record',
       'predeclared_literature_collision':'Meyer-Neldel deviation/non-Arrhenius descriptor already published at10.1002/anie.4940262'}
    p=OUT/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=protocol:raise RuntimeError('Protocol changed; create a new output version')
    else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    g=geometry_table(data);g.to_csv(OUT/'lattice_geometry_audit.csv')
    data=data.set_index('record_id')
    noise=pd.DataFrame(np.random.default_rng(61106).normal(size=(len(data),len(FACTORS))),index=data.index,columns=['noise2_'+str(j) for j in range(len(FACTORS))])
    output=[];factor_audit=[]
    with threadpool_limits(limits=1):
        for panel in protocol['panels']:
            for seed in protocol['seeds']:
                for fold in range(5):
                    stem=f'{panel}_seed{seed}_fold{fold}'
                    membership=pd.read_csv(PRIOR/'folds'/f'{stem}_membership.csv')
                    train=pd.read_csv(PRIOR/'folds'/f'{stem}_inner_targets.csv').set_index('record_id')
                    outer=pd.read_csv(PRIOR/'folds'/f'{stem}_meta.csv')
                    test=outer[outer['mode'].eq('controls_physical')].set_index('record_id')
                    train_ids=membership[membership.role.eq('outer_train')].record_id.tolist()
                    test_ids=test.index.tolist()
                    assert set(train_ids)==set(train.index) and not(set(train_ids)&set(test_ids))
                    new_train=[]
                    for infold in range(3):
                        q=membership[membership.role.eq('outer_train')&membership.inner_validation_fold.eq(infold)].record_id.tolist()
                        r=membership[membership.role.eq('outer_train')&membership.inner_validation_fold.ne(infold)].record_id.tolist()
                        part=contextual_features(data,g,r,q)
                        part['stage']='inner_validation';part['inner_fold']=infold;new_train.append(part)
                    nt=pd.concat(new_train).loc[train.index]
                    nx=contextual_features(data,g,train_ids,test_ids).loc[test.index]
                    for stage,frame in [('inner',nt),('outer',nx)]:
                        z=frame.copy().reset_index();z['panel']=panel;z['seed']=seed;z['fold']=fold;z['stage']=stage
                        factor_audit.append(z)
                    # Test base predictions/coverage are saved in existing OOF files.
                    mt=data.loc[test.index].copy()
                    pred=pd.read_csv(PRIOR/'folds'/f'{stem}_predictions.csv').pivot(index='record_id',columns='model',values='predicted').loc[test.index]
                    for model in pred:mt['p_'+model]=pred[model]
                    mt['p_median']=pred.median(axis=1);mt['p_std']=pred.std(axis=1,ddof=0)
                    mt['nearest_composition_L1']=test.nearest_composition_L1
                    element_cols=[c for c in data.columns if c.startswith('fraction_')]
                    unseen=~np.any(data.loc[train_ids,element_cols].to_numpy(float)>0,axis=0)
                    mt['unseen_element_atomic_fraction']=data.loc[test_ids,element_cols].to_numpy(float)[:,unseen].sum(axis=1)
                    # Fold-specific training median is exactly the v1 reference.
                    target_train=data.loc[train_ids].log10_sigma_S_cm.to_numpy(float)
                    mt['pred_relative_to_train_median']=mt.p_median-np.median(target_train)
                    tr=train.join(nt[FACTORS+['has_new_lattice_shape']]).join(noise)
                    te=mt.join(nx[FACTORS+['has_new_lattice_shape']]).join(noise)
                    baseline=META_NUM+PHYSICAL+['has_new_lattice_shape']
                    modes={'baseline':baseline,'new_bundle':baseline+FACTORS,'random_bundle':baseline+list(noise.columns)}
                    modes.update({'single:'+f:baseline+[f] for f in FACTORS})
                    for mode,columns in modes.items():
                        reg=meta_regressor(columns,seed+fold);reg.fit(tr,train.inner_OOF_residual_target)
                        correction=reg.predict(te)
                        bad=train.inner_OOF_shared_failure_target.to_numpy()
                        if len(np.unique(bad))==2:
                            clf=meta_classifier(columns);clf.fit(tr,bad);score=clf.predict_proba(te)[:,1]
                        else:score=np.full(len(te),bad.mean())
                        for j,rid in enumerate(test.index):
                            output.append({'panel':panel,'seed':seed,'fold':fold,'record_id':rid,'leakage_group_id':test.at[rid,'leakage_group_id'],
                                'mode':mode,'observed':test.at[rid,'observed'],'base_prediction':test.at[rid,'base_ensemble_prediction'],
                                'corrected_prediction':test.at[rid,'base_ensemble_prediction']+correction[j],
                                'true_shared_failure':test.at[rid,'true_shared_failure'],'failure_score':score[j]})
                    print(stem,'new-factor evaluation complete',flush=True)
    out=pd.DataFrame(output);out.to_csv(OUT/'outer_predictions.csv',index=False)
    pd.concat(factor_audit,ignore_index=True).to_csv(OUT/'fold_specific_factor_values.csv',index=False)
    summarize(out)

def summarize(out):
    rows=[]
    p=out.pivot(index=['panel','seed','record_id','leakage_group_id','observed'],columns='mode',values='corrected_prediction').reset_index()
    for panel,g in p.groupby('panel'):
        for mode in [c for c in p.columns if c.startswith('single:') or c in ['new_bundle','random_bundle']]:
            delta=abs(g.observed-g.baseline)-abs(g.observed-g[mode])
            cluster=g.assign(delta=delta).groupby('leakage_group_id').delta.mean().to_numpy()
            rng=np.random.default_rng(20261106);boot=cluster[rng.integers(0,len(cluster),size=(10000,len(cluster)))].mean(axis=1)
            alpha=.05/2 if mode=='new_bundle' else .05/(len(FACTORS)*2)
            lo,hi=np.quantile(boot,[alpha/2,1-alpha/2])
            rows.append({'panel':panel,'factor':mode,'n_records':g.record_id.nunique(),'groups':len(cluster),
                         'row_gain_dex':float(delta.mean()),'group_gain_dex':float(cluster.mean()),
                         'lo95':float(np.quantile(boot,.025)),'hi95':float(np.quantile(boot,.975)),
                         'multiplicity_widened_lo':float(lo),'multiplicity_widened_hi':float(hi),
                         'positive_seeds':int(g.assign(delta=delta).groupby('seed').delta.mean().gt(0).sum())})
    result=pd.DataFrame(rows);result.to_csv(OUT/'factor_metrics.csv',index=False)
    cls=[]
    for (panel,mode),g in out.groupby(['panel','mode']):
        w=1/g.leakage_group_id.map(g.leakage_group_id.value_counts()).to_numpy(float)
        cls.append({'panel':panel,'mode':mode,'row_AUROC':roc_auc_score(g.true_shared_failure,g.failure_score),
                    'group_AUROC':roc_auc_score(g.true_shared_failure,g.failure_score,sample_weight=w)})
    pd.DataFrame(cls).to_csv(OUT/'failure_discrimination.csv',index=False)
    print(result[result.factor.isin(['new_bundle','random_bundle'])].to_string(index=False),flush=True)

if __name__=='__main__':run()
