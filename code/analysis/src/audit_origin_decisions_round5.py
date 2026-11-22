"""Frozen round4 predictions: ranking/decision consequences, no new model selection."""
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .common import ROOT


def main():
    source=ROOT/'experiments/origin_invariance_round4/origin_predictions.csv'
    p=pd.read_csv(source)
    out=ROOT/'experiments/origin_decision_round5';out.mkdir(parents=True,exist_ok=True)
    protocol={'status':'posthoc decision audit of previously frozen models, not new external confirmation',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'ensemble':'median of three algorithms x three seeds; seeds are not independent experiments',
        'ranking_top_k':10,'threshold_log10_S_cm':-3.,'origin_choices':'same eight preselected round4 shifts',
        'scope':'our baselines only, no original USMNet inference, no measured ranking asserted'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    ensemble=p.groupby(['representation','name','shift']).prediction.agg(['median','min','max']).reset_index()
    ensemble.to_csv(out/'frozen_ensemble_predictions.csv',index=False)
    rows=[];flips=[];pairs=[]
    for rep,q in ensemble.groupby('representation'):
        matrix=q.pivot(index='name',columns='shift',values='median').sort_index()
        original=matrix[0]
        top0=set(original.sort_values(ascending=False,kind='stable').head(10).index)
        native_order=original.to_numpy();n=len(matrix)
        for shift in matrix:
            score=matrix[shift]
            top=set(score.sort_values(ascending=False,kind='stable').head(10).index)
            native_diff=native_order[:,None]-native_order[None,:]
            shifted_diff=score.to_numpy()[:,None]-score.to_numpy()[None,:]
            eligible=np.triu((native_diff!=0)&(shifted_diff!=0),1)
            reversed_count=int(((native_diff*shifted_diff<0)&eligible).sum())
            rows.append({'representation':rep,'shift':int(shift),'structures':n,'top10_overlap_with_native':len(top0&top),
                'spearman_with_native':float(spearmanr(original,score).statistic),
                'native_ensemble_fast_count':int(original.ge(-3).sum()),'shifted_ensemble_fast_count':int(score.ge(-3).sum()),
                'ensemble_fast_decision_flips':int((original.ge(-3)!=score.ge(-3)).sum()),
                'pairwise_ranking_reversals':reversed_count,'untied_pairs':int(eligible.sum())})
        for name,g in q.groupby('name'):
            fast=g.loc[g['min'].gt(-3),'shift'].tolist()
            slow=g.loc[g['max'].lt(-3),'shift'].tolist()
            flips.append({'representation':rep,'name':name,'all_nine_fast_origins':';'.join(map(str,fast)),
                'all_nine_slow_origins':';'.join(map(str,slow)),'has_unanimous_fast_to_slow_flip':bool(fast and slow)})
        values=matrix.to_numpy()
        for i in range(n):
            for j in range(i+1,n):
                diff=values[i]-values[j]
                if diff.min()<0 and diff.max()>0:
                    pairs.append({'representation':rep,'candidate_A':matrix.index[i],'candidate_B':matrix.index[j],
                        'min_A_minus_B_dex':float(diff.min()),'max_A_minus_B_dex':float(diff.max())})
    met=pd.DataFrame(rows);met.to_csv(out/'ranking_metrics.csv',index=False)
    f=pd.DataFrame(flips);f.to_csv(out/'unanimous_decision_flips.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'candidate_order_reversals.csv',index=False)
    summary={'source_scope':protocol['scope'],'rows':[]}
    for rep,g in met.groupby('representation'):
        part=f[f.representation.eq(rep)]
        summary['rows'].append({'representation':rep,'minimum_top10_overlap':int(g.top10_overlap_with_native.min()),
            'minimum_rank_spearman':float(g.spearman_with_native.min()),
            'maximum_ensemble_fast_decision_flips':int(g.ensemble_fast_decision_flips.max()),
            'structures_with_all_nine_fast_and_all_nine_slow_origins':int(part.has_unanimous_fast_to_slow_flip.sum())})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(met.to_string(index=False));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
