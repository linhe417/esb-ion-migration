"""Post-selection diagnostic: presence of metadata versus extrapolation distance, fixed cached nested splits."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .common import ROOT
from .run_feature_benchmarks import preprocess

def main():
    root=ROOT/'experiments/failure_round3';cache=root/'noise3_followup';out=root/'provenance_ablation';out.mkdir(exist_ok=True)
    from .fold_archive import restore as _restore_folds
    _restore_folds(root); _restore_folds(cache)  # zipped intermediates (src/fold_archive.py)
    protocol=json.loads((cache/'protocol.json').read_text())
    cats=['dataset','chemistry_class'];controls=[c for c in protocol['controls'] if c not in cats]
    modes={'controls':controls,'flag_only':controls+['same_comp_DOI_highT_source_evidence'],
           'gap_only':controls+['inverse_T_extrapolation_gap'],
           'full_provenance':controls+protocol['provenance_candidates']}
    selection={'status':'posthoc ablation after observing original provenance signal; no independent confirmation',
               'modes':modes,'regressor':protocol['regressor'],'no_hyperparameter_tuning':True}
    (out/'protocol.json').write_text(json.dumps(selection,indent=2))
    truth=pd.read_csv(root/'outer_predictions.csv');truth=truth[truth['mode'].eq('controls')].set_index(['seed','record_id'])
    rows=[]
    with threadpool_limits(limits=1):
      for seed in [17,42,2026]:
       for fold in range(5):
        stem=f'seed{seed}_fold{fold}'
        a=pd.read_csv(cache/(stem+'_meta_training_features.csv'))
        b=pd.read_csv(cache/(stem+'_meta_test_features.csv'))
        for mode,columns in modes.items():
            model=Pipeline([('transform',preprocess(columns,cats,[])),('regressor',HistGradientBoostingRegressor(
                loss='absolute_error',max_iter=80,max_depth=3,max_leaf_nodes=7,min_samples_leaf=25,l2_regularization=10,
                learning_rate=.05,early_stopping=False,random_state=seed+fold))])
            model.fit(a,a.inner_residual_target);corr=model.predict(b)
            for j,r in enumerate(b.itertuples()):
                target=truth.loc[(seed,r.record_id)]
                rows.append({'seed':seed,'fold':fold,'record_id':r.record_id,'leakage_group_id':r.leakage_group_id,
                    'mode':mode,'observed':target.observed,'prediction':target.ensemble_prediction+corr[j],
                    'source_flag':r.same_comp_DOI_highT_source_evidence})
    p=pd.DataFrame(rows);p.to_csv(out/'outer_predictions.csv',index=False)
    q=p.pivot(index=['seed','record_id','leakage_group_id','observed','source_flag'],columns='mode',values='prediction').reset_index()
    result=[]
    for base,plus in [('controls','flag_only'),('controls','gap_only'),('flag_only','full_provenance')]:
        q['gain']=abs(q.observed-q[base])-abs(q.observed-q[plus])
        g=q.groupby('leakage_group_id').gain.mean().to_numpy();rng=np.random.default_rng(31106)
        bs=g[rng.integers(0,len(g),size=(5000,len(g)))].mean(1)
        result.append({'base':base,'plus':plus,'group_gain_dex':float(g.mean()),
            'conditional_lo95':float(np.quantile(bs,.025)),'conditional_hi95':float(np.quantile(bs,.975))})
    pd.DataFrame(result).to_csv(out/'metrics.csv',index=False);print(pd.DataFrame(result).to_string(index=False))

if __name__=='__main__':main()
