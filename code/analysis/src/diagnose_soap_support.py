"""Diagnose frozen SOAP-pilot extrapolation without changing fitted predictions or tuning models."""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from .common import ROOT

def main():
    folder=ROOT/'experiments/feature_study_v1'
    pred=pd.read_csv(folder/'OOF_predictions.csv')
    members=pd.read_csv(folder/'fold_membership.csv')
    members=members[members.panel.eq('SOAP_pilot') & members.seed.eq(17)]
    with np.load(ROOT/'data/processed/feature_study_v1/SOAP_features.npz',allow_pickle=False) as z:
        data=pd.DataFrame(z['mean'],index=z['record_ids'])
    rows=[]
    for fold,part in members.groupby('fold'):
        train=part.loc[part.role.eq('train'),'record_id'].tolist();test=part.loc[part.role.eq('test'),'record_id'].tolist()
        scaler=StandardScaler().fit(data.loc[train])
        tx=scaler.transform(data.loc[train]);qx=scaler.transform(data.loc[test])
        pca=PCA(n_components=len(train)-1,svd_solver='full').fit(tx)
        tp=pca.transform(tx);qp=pca.transform(qx)
        radius=max(np.linalg.norm(tp,axis=1).max(),1e-12)
        raw_nonzero=np.any(np.abs(data.loc[train].to_numpy())>1e-12,axis=0)
        rawtrain=data.loc[train].to_numpy()
        for i,rid in enumerate(test):
            q=data.loc[rid].to_numpy()
            zero_fraction=float(np.mean((np.abs(q)>1e-12)&~raw_nonzero))
            out_fraction=float(np.mean((q<rawtrain.min(axis=0)-1e-10)|(q>rawtrain.max(axis=0)+1e-10)))
            selected=pred[pred.panel.eq('SOAP_pilot')&pred.seed.eq(17)&pred.record_id.eq(rid)&pred.model.eq('Ridge')&pred.representation.eq('composition_structure_SOAP')]
            rows.append({'record_id':rid,'fold':int(fold),'train_records':len(train),
                'query_PCA_radius_over_max_train_radius':float(np.linalg.norm(qp[i])/radius),
                'fraction_channels_nonzero_only_in_query':zero_fraction,
                'fraction_channels_outside_training_range':out_fraction,
                'frozen_Ridge_error_dex':float(selected.error_dex.iloc[0]),
                'scope':'posthoc covariate-support diagnostic; no new model fit to target, no physics inference'})
    pd.DataFrame(rows).to_csv(folder/'SOAP_support_diagnostic.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
