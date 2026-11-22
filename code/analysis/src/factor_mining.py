"""Small, frozen, exploratory factor screen with grouped out-of-fold evaluation.

This is a discovery screen, not confirmation of a selected factor or mechanism.
No label-dependent factor generation, coefficient tuning, or split search.
"""
from pathlib import Path
import json, math, hashlib, platform
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from .common import ROOT, composition
from .unify_datasets import ELEMENTS

SEED=20261105
BOOT=5000
RESULT=ROOT/'experiments/factor_mining_v1'
ANIONS={'O','S','Se','Te','F','Cl','Br','I','N','H'}
CAT=['chemistry_class','dataset']
CONTROLS=['T_offset_K','T_is_known']
FACTORS={
 'Li_atomic_fraction':('composition','Li atom count / all nominal atoms; not mobile-carrier fraction'),
 'Li_to_anion_proxy_ratio':('composition','Li / atoms in fixed O,S,Se,Te,F,Cl,Br,I,N,H set; nominal proxy'),
 'nonLi_cation_composition_entropy':('composition','Shannon entropy of non-Li elements outside the fixed anion set; not crystallographic disorder'),
 'all_element_composition_entropy':('composition','Shannon entropy of nominal elemental fractions; not site entropy'),
 'n_elements':('composition','Number of nonzero nominal elements'),
 'oxygen_atomic_fraction':('composition','O / all nominal atoms'),
 'sulfur_atomic_fraction':('composition','S / all nominal atoms'),
 'halogen_atomic_fraction':('composition','(F+Cl+Br+I) / all nominal atoms'),
 'volume_per_nominal_atom_A3':('cell_metadata','Experimental cell volume / atomic count in OBELiX True Composition'),
 'nominal_Li_number_density_A3_inv':('cell_metadata','Li count in OBELiX True Composition / experimental cell volume; not mobile-ion density'),
}

def entropy(values):
    a=np.array([x for x in values if x>0],dtype=float)
    if not len(a):return 0.
    a/=a.sum();return float(-np.dot(a,np.log(a)))

def cell_values(row):
    if row.dataset!='obelix':return np.nan,np.nan
    try:
        a,b,c=[float(getattr(row,'lattice_'+x+'_A')) for x in ['a','b','c']]
        angles=[math.radians(float(getattr(row,'lattice_'+x+'_deg'))) for x in ['alpha','beta','gamma']]
        ca,cb,cg=map(math.cos,angles)
        rad=1+2*ca*cb*cg-ca*ca-cb*cb-cg*cg
        if min(a,b,c)<=0 or rad<=0:return np.nan,np.nan
        vol=a*b*c*math.sqrt(rad)
        true=composition(json.loads(row.source_payload_json)['True Composition'])
        if set(true)-ELEMENTS or min(true.values())<0:return np.nan,np.nan
        # True Composition already describes the cell; do not multiply by Z twice.
        n=sum(true.values());li=true.get('Li',0)
        if n<=0 or li<=0:return np.nan,np.nan
        return vol/n,li/vol
    except (ValueError,KeyError,TypeError,IndexError):return np.nan,np.nan

def cell_formula_gap(row):
    if row.dataset!='obelix':return np.nan
    try:
        a=composition(json.loads(row.source_payload_json)['True Composition'])
        b=json.loads(row.stoichiometry_json)
        return max(abs(a.get(e,0)/sum(a.values())-b.get(e,0)/sum(b.values())) for e in set(a)|set(b))
    except (ValueError,KeyError,ZeroDivisionError,IndexError):return np.nan

def build_factors(d):
    rows=[]
    for r in d.itertuples():
        c=json.loads(r.stoichiometry_json);n=sum(c.values());li=c.get('Li',0)
        an=sum(c.get(e,0) for e in ANIONS)
        v,density=cell_values(r)
        row={'record_id':r.record_id, 'Li_atomic_fraction':li/n,
             'Li_to_anion_proxy_ratio':li/an if an>0 else np.nan,
             'nonLi_cation_composition_entropy':entropy([x for e,x in c.items() if e not in ANIONS|{'Li'}]),
             'all_element_composition_entropy':entropy(c.values()),'n_elements':len(c),
             'oxygen_atomic_fraction':c.get('O',0)/n,'sulfur_atomic_fraction':c.get('S',0)/n,
             'halogen_atomic_fraction':sum(c.get(e,0) for e in ['F','Cl','Br','I'])/n,
             'volume_per_nominal_atom_A3':v,'nominal_Li_number_density_A3_inv':density}
        for e in sorted(ELEMENTS):row['fraction_'+e]=c.get(e,0)/n
        rows.append(row)
    f=pd.DataFrame(rows)
    f['negative_control_noise']=np.random.default_rng(SEED).standard_normal(len(f))
    return f

def make_model(kind,numeric,seed):
    transform=ColumnTransformer([
      ('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),
      ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],sparse_threshold=0)
    model=Ridge(alpha=10.) if kind=='controls_ridge' else RandomForestRegressor(
        n_estimators=64,min_samples_leaf=5,max_features=1.,random_state=seed,n_jobs=1)
    return make_pipeline(transform,model)

def group_metrics(y,base,plus,groups,folds,seed):
    errors=pd.DataFrame({'base':abs(y-base),'plus':abs(y-plus),'group':groups,'fold':folds})
    errors['gain']=errors.base-errors.plus
    g=errors.groupby('group').gain.mean().to_numpy()
    rng=np.random.default_rng(seed)
    # Conditional uncertainty for this screen; does not adjust for selecting a winner.
    boot=g[rng.integers(0,len(g),size=(BOOT,len(g)))].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    fs=errors.groupby('fold').gain.mean()
    return {'row_weighted_MAE_base_dex':float(errors.base.mean()),'row_weighted_MAE_plus_dex':float(errors.plus.mean()),
            'row_weighted_gain_dex':float(errors.gain.mean()),'group_weighted_gain_dex':float(g.mean()),
            'conditional_group_bootstrap_lo95':float(lo),'conditional_group_bootstrap_hi95':float(hi),
            'positive_folds':int(fs.gt(0).sum()),'n_folds':len(fs),'n_leakage_groups':len(g)}

def run(panels=('composition','cell_metadata'),exclude_cell_formula_mismatch=False,exclude_suspect=False):
    global RESULT
    if exclude_cell_formula_mismatch:RESULT=ROOT/'experiments/factor_mining_v1_cell_formula_checked'
    if exclude_suspect:RESULT=ROOT/'experiments/factor_mining_v2_clean'
    RESULT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/processed/unified/reported_rt_candidates.csv'
    d=pd.read_csv(source,keep_default_na=False)
    excluded=[]
    if exclude_suspect:
        flags=pd.read_csv(ROOT/'data/processed/label_audit_v2/record_flags.csv',keep_default_na=False)
        excluded=sorted(flags.loc[flags.tier.eq('suspect'),'record_id'])
        d=d[~d.record_id.isin(excluded)].reset_index(drop=True)
    f=build_factors(d);d=d.merge(f,on='record_id',validate='one_to_one',suffixes=('','_factor'))
    d['cell_formula_fraction_gap']=[cell_formula_gap(r) for r in d.itertuples()]
    audit=d[d.dataset.eq('obelix')][['record_id','formula_raw','source_payload_json','cell_formula_fraction_gap']].copy()
    audit['cell_formula_consistency_pass']=audit.cell_formula_fraction_gap.le(.005)
    audit.to_csv(RESULT/'cell_formula_audit.csv',index=False)
    d['T_is_known']=d.measurement_temperature_K.ne('').astype(float)
    d['T_offset_K']=pd.to_numeric(d.measurement_temperature_K,errors='coerce').fillna(298.15)-298.15
    # Freeze and save the complete factor list and settings before fitting anything.
    config={'seed':SEED,'bootstrap_draws':BOOT,'factors':FACTORS,'negative_control':'independent standard normal, frozen seed',
            'panels_run':list(panels),'exclude_cell_formula_mismatch':exclude_cell_formula_mismatch,
            'exclude_suspect':exclude_suspect,'excluded_suspect_record_ids':excluded,
            'clean_rerun_note':'label_audit_v2 suspect tier removed; same frozen factors and models as v1; reanalysis after v1 results were seen' if exclude_suspect else '',
            'cell_formula_check':'max elemental fractional discrepancy <=0.005; structural-feature sensitivity only, not original-label editing',
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'input_records':len(d),'selection':'current primary-clean RT candidates; no secondary Laskowski',
            'splits':'5-fold GroupKFold using pre-existing composition+DOI transitive leakage groups',
            'models':{'controls_ridge':{'alpha':10,'controls':CAT+CONTROLS},
                      'composition_RF':{'trees':64,'leaf':5,'features':'fixed elemental fractions + controls','jobs':1}},
            'interpretation':'exploratory screen; no winner confirmation, no multiple-testing significance claims; no pristine external holdout',
            'bootstrap_limitation':'conditional on these fitted OOF models and discovery sample; does not include factor selection uncertainty',
            'limitations':['RT often only declared; bulk/total mostly unknown; direct/extrapolated often unknown',
                           'Composition entropy is not crystallographic disorder.',
                           'Derived composition factors contain no independent information beyond exact elemental composition.',
                           'MAE gains from such factors can reflect model representation and finite-sample behavior.',
                           'Cell metadata and True Composition may have unresolved matching uncertainty.',
                           'A single fixed CV assignment and model seed in this first pilot; broader validation remains necessary.'],
            'environment':{'python':platform.python_version(),'pandas':pd.__version__}}
    (RESULT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    f.to_csv(RESULT/'factor_values.csv',index=False)
    element_cols=['fraction_'+e for e in sorted(ELEMENTS)]
    rows=[];predictions=[];splitlog=[]
    for panel in panels:
        eligible=d.copy() if panel=='composition' else d[d.volume_per_nominal_atom_A3.notna()&d.nominal_Li_number_density_A3_inv.notna()].copy()
        if panel=='cell_metadata' and exclude_cell_formula_mismatch:
            eligible=eligible[eligible.cell_formula_fraction_gap.le(.005)].copy()
        factors=[k for k,(p,_) in FACTORS.items() if p==panel]+['negative_control_noise']
        for factor in factors:
            q=eligible[eligible[factor].notna()].reset_index(drop=True)
            y=q.log10_sigma_S_cm.to_numpy(float);groups=q.leakage_group_id.to_numpy()
            splits=list(GroupKFold(n_splits=5).split(q,groups=groups))
            folds=np.full(len(q),-1)
            for fold,(tr,te) in enumerate(splits):
                folds[te]=fold
                c_overlap=set(q.iloc[tr].composition_key)&set(q.iloc[te].composition_key)
                doi_tr={x for ds in q.iloc[tr].doi_normalized for x in ds.split(';') if x}
                doi_te={x for ds in q.iloc[te].doi_normalized for x in ds.split(';') if x}
                assert not c_overlap and not doi_tr&doi_te
                for subset,ids in [('train',tr),('test',te)]:
                    for j in ids:splitlog.append({'panel':panel,'factor':factor,'fold':fold,'subset':subset,'record_id':q.at[j,'record_id'],'leakage_group_id':groups[j]})
            raw_ic=float(spearmanr(q[factor],y).statistic)
            for kind in ['controls_ridge','composition_RF']:
                base=np.empty(len(q));plus=np.empty(len(q));factor_resid=np.empty(len(q));fold_ic=[]
                numeric=CONTROLS+(element_cols if kind=='composition_RF' else [])
                for fold,(tr,te) in enumerate(splits):
                    seed=SEED+fold
                    model=make_model(kind,numeric,seed);model.fit(q.iloc[tr],y[tr]);base[te]=model.predict(q.iloc[te])
                    model=make_model(kind,numeric+[factor],seed);model.fit(q.iloc[tr],y[tr]);plus[te]=model.predict(q.iloc[te])
                    if kind=='controls_ridge':
                        nuisance=make_model('controls_ridge',CONTROLS,seed)
                        nuisance.fit(q.iloc[tr],q.iloc[tr][factor]);factor_resid[te]=q.iloc[te][factor]-nuisance.predict(q.iloc[te])
                        fold_ic.append(float(spearmanr(factor_resid[te],y[te]-base[te]).statistic))
                metrics=group_metrics(y,base,plus,groups,folds,SEED)
                row={'panel':panel,'factor':factor,'baseline':kind,'n_records':len(q),
                     'n_compositions':q.composition_key.nunique(),'raw_rank_IC':raw_ic,
                     'OOF_controls_residual_rank_IC':float(spearmanr(factor_resid,y-base).statistic) if kind=='controls_ridge' else np.nan,
                     'fold_residual_rank_ICs':json.dumps(fold_ic),
                     'is_negative_control':factor=='negative_control_noise',**metrics}
                rows.append(row)
                for j in range(len(q)):
                    predictions.append({'panel':panel,'factor':factor,'baseline':kind,'record_id':q.at[j,'record_id'],
                                        'fold':folds[j],'leakage_group_id':groups[j],'observed_log10_sigma':y[j],
                                        'base_prediction':base[j],'plus_factor_prediction':plus[j]})
            print(panel,factor,'complete',len(q),'records',flush=True)
    results=pd.DataFrame(rows)
    results.to_csv(RESULT/'factor_screen.csv',index=False)
    pd.DataFrame(predictions).to_csv(RESULT/'oof_predictions.csv',index=False)
    pd.DataFrame(splitlog).drop_duplicates().to_csv(RESULT/'split_membership.csv',index=False)
    write_report(results,config)
    return results

def write_report(r,config):
    rf=r[r.baseline.eq('composition_RF')].sort_values(['panel','group_weighted_gain_dex'],ascending=[True,False])
    lines=[]
    for x in rf.itertuples():
        lines.append(f'| {x.panel} | {x.factor} | {x.n_records} | {x.raw_rank_IC:.3f} | {x.group_weighted_gain_dex:+.4f} | [{x.conditional_group_bootstrap_lo95:+.4f}, {x.conditional_group_bootstrap_hi95:+.4f}] | {x.positive_folds}/5 |')
    text='''# 因子挖掘试跑 v1

本轮固定10个科学候选指标，组成面板与晶胞元数据面板各加一个随机高斯负对照。目标为log10(S/cm)，只使用已清洗的室温候选；这是探索筛选，不是因子或物理机制的确认。

| 面板 | 指标 | 记录数 | 原始Rank IC | 超过组成RF基线的组等权MAE改善/dex | 条件性组bootstrap95%区间 | 行等权改善为正的折数 |
|---|---|---:|---:|---:|---|---:|
'''+ '\n'.join(lines)+'''

正的MAE改善表示加入指标后误差降低。组等权先计算每个组成+DOI传递连通组的平均差，再平均各组，降低大量来源重复记录的权重。区间按连通组重采样5000次，只描述本轮固定预测的条件性不确定性；没有计入挑选最优因子、改变划分和模型的选择偏差，不作为多重检验调整后的显著性。

## 与量化挖因子的对应

- 因子：有明确计算公式的组成/结构指标。不是自动生成海量表达式后挑最高相关性。
- 收益标签：这里换成实验log10电导率。
- Rank IC：Spearman相关；同时报告按来源、粗化学类别、已知温度拟合后得到的交叉拟合残差相关。
- 行业中性化：对应控制化学类别、数据来源和已知温度；这些有限控制无法消除未知制备条件等混杂。
- 样本外验证：5折按共享组成与任一DOI的传递连通组分开，逐折检查组成与DOI交集均为0；不用普通随机切分。
- 增量价值：分别比较控制变量Ridge和固定组成RF基线；同一因子有无加入时使用完全相同的验证行。
- 负对照：加入独立高斯噪声，检查有限样本与模型随机性是否也会产生表面改善。

## 必须保留的解释边界

组成因子是原始组成的确定函数，不能据此声称新增了独立物理信息；改善可能来自表达方式和模型的有限样本行为。组成Shannon熵不是晶体位点无序，更不是直接测得的热力学熵。名义锂数密度也不是可迁移载流子密度。

晶胞体积用原表a,b,c及alpha,beta,gamma计算。OBELiX True Composition已表示晶胞原子数，不再乘一次Z。该面板不使用扰动CIF坐标，但原表的晶胞/化学式对应仍可能存在未识别问题。

本轮只运行一个固定划分和随机种子，不声明独立外部验证，也未进行候选胜者的确认性检验。标签曾在本项目其他分析中被查看；这些数据不算全新封存测试集。bulk/total以及直接/外推信息的缺失仍然限制物理推断。

后续只有在冻结候选后，跨划分/随机种子、跨材料家族、来源平衡、反证与新独立数据验证均支持时，才考虑将其升级为科学假设的证据。若扩展到大量表达式，须把候选选择放进训练环节并设计适当的多重检验/置换检验；不能继续查看同一测试集反复选最好结果。

方法参考：[Cawley & Talbot, JMLR 2010](https://www.jmlr.org/papers/v11/cawley10a.html)，[Ambroise & McLachlan, PNAS 2002](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442/)。这些工作说明了筛选与性能评估共用数据所造成的选择偏差；不提供本项目候选的新颖性证明。

复现：`python3 run_factor_mining.py`。配置和候选在训练前写入`experiments/factor_mining_v1/config.json`；因子值、逐条OOF预测和每折成员均保存于同目录。所有主数据文件保持原样。
'''
    report='factor_mining_cell_formula_sensitivity.md' if config['exclude_cell_formula_mismatch'] else 'factor_mining_pilot.md'
    if config.get('exclude_suspect'):
        report='factor_mining_clean_rerun.md'
        text=f'本文件是标签审计v2之后的清理重跑：排除{len(config["excluded_suspect_record_ids"])}条可疑记录，晶胞面板同时排除化学式不一致记录；候选、模型、划分方式与v1相同。v1结果此前已查看，这是复测而非新的确认性试验。输出在experiments/factor_mining_v2_clean。\n\n'+text
    elif config['exclude_cell_formula_mismatch']:
        text='本文件是第一轮试跑后的结构字段一致性敏感性检验，仅重跑晶胞面板；原试跑保留在factor_mining_v1。排除规则为True Composition与主组成的最大元素原子分数差超过0.005，容许原表舍入。该检查发现r5y的Li2CdCl4与Li1.6Cd8Cl32不一致；仅排除该条结构因子，不更改其任何原始值或主组成标签。\n\n'+text
    (ROOT/'reports'/report).write_text(text)
    print(rf[['panel','factor','group_weighted_gain_dex','conditional_group_bootstrap_lo95','conditional_group_bootstrap_hi95']].to_string(index=False))

if __name__=='__main__':run()
