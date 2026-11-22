"""Frozen low-cost baseline; random split is explicitly a leakage diagnostic."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from common import ROOT, OUT, connected_groups
from build_features import build

def main():
    all_df=pd.read_csv(OUT/'cleaned_dataset.csv')
    all_df['component']=connected_groups(all_df.fillna({'doi_key':''}))
    d=all_df[all_df.eligible_exact_label].reset_index(drop=True)
    y=d.log10_sigma.to_numpy(); rows=[]; predictions=[]
    for seed in [17,42,2026]:
        splits={'random_diagnostic':train_test_split(np.arange(len(d)),test_size=.25,random_state=seed),
                'composition_doi_components':next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(d,groups=d.component)),
                'official':(np.flatnonzero(d.official_split.eq('train')),np.flatnonzero(d.official_split.eq('test')))}
        for family in ['oxide / oxyanion','sulfide / thioanion','halide (no O/S)']:
            te=np.flatnonzero(d.chemical_family.eq(family)); tr=np.flatnonzero(~d.chemical_family.eq(family))
            # Purge connected sources/compositions touching held-out chemistry.
            tr=tr[~d.iloc[tr].component.isin(d.iloc[te].component).to_numpy()]
            if len(te)>=5 and len(tr)>=10: splits['leave_chemistry_out:'+family]=(tr,te)
        for split,(tr,te) in splits.items():
            for mode in ['composition','composition_cell']:
                x=build(d,mode)
                models={'median':DummyRegressor(strategy='median'),'RF':RandomForestRegressor(n_estimators=128,min_samples_leaf=3,max_features=1.,random_state=seed,n_jobs=1)}
                if mode=='composition': models.pop('median')
                for name,model in models.items():
                    pipe=make_pipeline(SimpleImputer(strategy='median'),model)
                    pipe.fit(x.iloc[tr],y[tr]); pred=pipe.predict(x.iloc[te])
                    overlap=len(set(d.iloc[tr].composition_key)&set(d.iloc[te].composition_key))
                    rows.append({'seed':seed,'split':split,'features':mode,'model':name,'n_train':len(tr),'n_test':len(te),
                        'mae_dex':float(np.mean(np.abs(y[te]-pred))),'composition_overlap':overlap,
                        'component_overlap':len(set(d.iloc[tr].component)&set(d.iloc[te].component))})
                    for j,k in enumerate(te): predictions.append({'ID':d.iloc[k].ID,'seed':seed,'split':split,'features':mode,'model':name,'observed':y[k],'predicted':pred[j]})
    pd.DataFrame(rows).to_csv(ROOT/'experiments/baseline_metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(ROOT/'experiments/baseline_predictions.csv',index=False)
    (ROOT/'experiments/baseline_config.json').write_text(json.dumps({'seeds':[17,42,2026],'RF':{'n_estimators':128,'min_samples_leaf':3,'max_features':1.,'n_jobs':1},
        'tuning':'none','censored':'excluded, not assigned values','connected_components_built_before_exclusions':True,
        'interpretation':'Official test inspected once for exploratory baseline; future confirmatory claims require fresh external data.'},indent=2))
    print(pd.DataFrame(rows).groupby(['split','features','model']).mae_dex.agg(['mean','std']).to_string())
if __name__=='__main__': main()
