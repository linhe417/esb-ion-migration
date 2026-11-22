"""Label audit v2: flag convention-type label problems without deleting or editing any record.

Rules are fixed before looking at model errors. Strong = direct same-paper evidence;
medium = physical/format signature; weak = same composition but different paper.
  F1a extrapolation_same_paper       strong  another record, same composition + shared DOI, lowest measured T > 308.15 K
  F1b extrapolation_other_paper      weak    same composition, extrapolation evidence only in a different paper
  F1c below_1e-12                    medium  RT value < 1e-12 S/cm, below routine direct impedance range
  F2a power_of_ten_low               medium  value exactly 10^n with n <= -8 (bound or order-of-magnitude placeholder)
  F2b bound_same_paper               strong  same composition + shared DOI reported as '<' bound elsewhere
  F3  same_paper_conflict_1dex       strong  same composition + shared DOI, two RT records differ by >= 1 dex
  F5  quarantined_round1             strong  four records isolated in the frozen round-1 feature study
  F4  cross_paper_near_identical     dependence only (possible re-reported copy), does not change the tier
"""
import json
import numpy as np
import pandas as pd
from .common import ROOT
from .data_quality_diagnosis import dois,publication_pairs,noise_summary

OUT=ROOT/'data/processed/label_audit_v2'
UNI=ROOT/'data/processed/unified'
STRONG=['F1a_extrapolation_same_paper','F2b_bound_same_paper','F3_same_paper_conflict_1dex','F5_quarantined_round1']
MEDIUM=['F1c_below_1e-12','F2a_power_of_ten_low']
WEAK=['F1b_extrapolation_other_paper']


def evidence_index(m):
    """composition -> list of (DOI set, kind) for extrapolation and bound records in all sources."""
    idx={}
    for r in m.itertuples():
        kinds=[]
        try:
            if float(r.lowest_extrapolation_temperature_K)>308.15:kinds.append('extrapolation')
        except (TypeError,ValueError):pass
        if r.sigma_relation=='<':kinds.append('bound')
        for k in kinds:idx.setdefault(r.composition_key,[]).append((dois(r.doi_normalized),k,r.record_id))
    return idx


def flag_rows(d,m,conflict_ids=frozenset(),quarantine=frozenset(),copies=frozenset()):
    idx=evidence_index(m);out=[]
    for r in d.itertuples():
        own=dois(r.doi_normalized);v=float(r.log10_sigma_S_cm);ev=idx.get(r.composition_key,[])
        f={'record_id':r.record_id}
        same=[x for x in ev if x[0]&own and x[2]!=r.record_id];other=[x for x in ev if not x[0]&own]
        f['F1a_extrapolation_same_paper']=any(k=='extrapolation' for _,k,_ in same)
        f['F1b_extrapolation_other_paper']=any(k=='extrapolation' for _,k,_ in other) and not f['F1a_extrapolation_same_paper']
        f['F1c_below_1e-12']=v<-12
        f['F2a_power_of_ten_low']=abs(v-round(v))<1e-6 and v<=-8
        f['F2b_bound_same_paper']=any(k=='bound' for _,k,_ in same)
        f['F3_same_paper_conflict_1dex']=r.record_id in conflict_ids
        f['F5_quarantined_round1']=r.record_id in quarantine
        f['F4_cross_paper_near_identical']=(r.composition_key,r.doi_normalized) in copies
        f['evidence_record_ids']=';'.join(sorted({x[2] for x in same+other}))
        out.append(f)
    f=pd.DataFrame(out)
    f['tier']=np.where(f[STRONG+MEDIUM].any(axis=1),'suspect',np.where(f[WEAK].any(axis=1),'caution','clean'))
    return f


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(UNI/'measurement_records.csv',keep_default_na=False,low_memory=False)
    rt=pd.read_csv(UNI/'reported_rt_candidates.csv',keep_default_na=False,low_memory=False)
    rt['log10_sigma_S_cm']=pd.to_numeric(rt.log10_sigma_S_cm)
    links=pd.read_csv(UNI/'cross_source_links.csv',keep_default_na=False,low_memory=False)
    links=links[links.record_id_a.isin(rt.record_id)&links.record_id_b.isin(rt.record_id)]
    big=links[pd.to_numeric(links.abs_delta_log10_sigma)>=1]
    conflict=frozenset(big.record_id_a)|frozenset(big.record_id_b)
    quarantine=frozenset(json.loads((ROOT/'experiments/feature_study_v1/protocol.json').read_text())['quarantine_record_ids'])
    pairs=publication_pairs(rt);near=pairs[pairs.abs_delta_dex<.005]
    copies=frozenset(zip(near.composition_key,near.doi_a))|frozenset(zip(near.composition_key,near.doi_b))
    f=flag_rows(rt,m,conflict,quarantine,copies)
    full=rt[['record_id','dataset','formula_raw','composition_key','doi_normalized','sigma_raw','log10_sigma_S_cm']].merge(f,on='record_id')
    full.to_csv(OUT/'record_flags.csv',index=False)
    flags=STRONG+MEDIUM+WEAK+['F4_cross_paper_near_identical']
    # Does cleaning make independent publications agree better?
    floor=[]
    for label,keep in [('all 1393',rt.record_id),('clean+caution',full.record_id[full.tier!='suspect']),('clean only',full.record_id[full.tier=='clean'])]:
        p=publication_pairs(rt[rt.record_id.isin(set(keep))]);p=p[p.abs_delta_dex>=.005]
        floor.append(noise_summary(p,label))
    band=pd.cut(full.log10_sigma_S_cm,[-99,-12,-8,-5,-3,99],labels=['<1e-12','1e-12..1e-8','1e-8..1e-5','1e-5..1e-3','>1e-3'])
    summary={'records':len(full),'tier_counts':full.tier.value_counts().to_dict(),
        'flag_counts':{k:int(full[k].sum()) for k in flags},
        'tier_by_dataset':full.groupby(['dataset','tier']).size().unstack(fill_value=0).to_dict('index'),
        'tier_by_band':full.groupby([band,'tier'],observed=True).size().unstack(fill_value=0).to_dict('index'),
        'noise_floor_by_tier':floor,
        'same_paper_rt_pairs':int(len(links)),'same_paper_rt_pairs_exact_0.01dex':float((pd.to_numeric(links.abs_delta_log10_sigma)<.01).mean()),
        'rules':__doc__}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,default=str))
    print(json.dumps({k:v for k,v in summary.items() if k!='rules'},indent=2,default=str))


if __name__=='__main__':main()
