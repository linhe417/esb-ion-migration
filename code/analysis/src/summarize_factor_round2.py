"""Summarize round2 with novelty boundaries and failed candidate tests intact."""
from pathlib import Path
import os,json,hashlib
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'experiments/mplconfig'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT
from .contextual_failure_factors import OUT,FACTORS
from .thermal_failure_factors import OUT as TOUT

def run():
    a=pd.read_csv(OUT/'factor_metrics.csv')
    s=pd.read_csv(OUT/'selected_factor_chemistry_stress/metrics.csv')
    t=pd.read_csv(TOUT/'metrics.csv')
    weak=a[a.factor.eq('single:chemical_reference_log_shape_shift')&a.panel.eq('composition_matched_cell')].iloc[0]
    bundle=a[a.factor.eq('new_bundle')]
    novelty=[
      {'candidate_family':'Non-Arrhenius / Meyer-Neldel deviation','novelty_status':'already_published_concept',
       'source':'https://onlinelibrary.wiley.com/doi/full/10.1002/anie.4940262','doi':'10.1002/anie.4940262',
       'evidence':'Primary publisher-indexed article and PubMed abstract: A Descriptor for Non-Arrhenius Ion Transport Enables Design of Sulfide Superionic Conductors',
       'decision':'Use as existing-physics baseline; do not claim as our new descriptor'},
      {'candidate_family':'Chemical/structural neighbourhood mismatch for shared failures','novelty_status':'exact_application_not_confirmed',
       'source':'https://www.nature.com/articles/s43246-024-00731-w','doi':'10.1038/s43246-024-00731-w',
       'evidence':'Prior materials OOD work already examines representational coverage and shared biases; targeted searches did not establish novelty of this exact use',
       'decision':'Exploratory representation candidate; lack of search hit is not proof of originality'},
      {'candidate_family':'Bravais translation minima and relative lattice deformation','novelty_status':'mathematical_concepts_not_claimed_novel',
       'source':'local finite-lattice construction and invariance checks','doi':'',
       'evidence':'Geometric quantities and their training-relative combinations, not measured migration topology',
       'decision':'No new physical-law or diffusion-path interpretation'},
      {'candidate_family':'High-T-only curvature as an RT-error predictor','novelty_status':'new_relationship_unconfirmed; base_physics_known',
       'source':'https://onlinelibrary.wiley.com/doi/full/10.1002/anie.4940262','doi':'10.1002/anie.4940262',
       'evidence':'High-T-assisted prediction contains additional experimental observations; same-sample/RT-extrapolation status unresolved',
       'decision':'No originality or independent-validation claim'}]
    pd.DataFrame(novelty).to_csv(ROOT/'reports/factor_round2_novelty_audit.csv',index=False)
    status=[]
    for factor in FACTORS:
        z=a[a.factor.eq('single:'+factor)]
        status.append({'factor':factor,'screen_status':'no_confirmed_positive_increment',
                       'positive_multiplicity_widened_lower_bound_panels':int(z.multiplicity_widened_lo.gt(0).sum()),
                       'novelty':'unconfirmed; composite representation is not a discovery',
                       'followup':'failed chemistry stress' if factor=='chemical_reference_log_shape_shift' else 'no upgrade based on this screen'})
    pd.DataFrame(status).to_csv(ROOT/'reports/factor_round2_candidate_status.csv',index=False)
    summary={'date':'2026-11-06','new_contextual_candidates':8,'cell_records':501,'cell_compositions':426,'leakage_groups':108,
             'confirmed_new_factors':0,'weak_candidate':'chemical_reference_log_shape_shift',
             'weak_candidate_group_gain_dex':float(weak.group_gain_dex),
             'weak_candidate_unadjusted_conditional_CI95':[float(weak.lo95),float(weak.hi95)],
             'weak_candidate_multiplicity_widened_CI':[float(weak.multiplicity_widened_lo),float(weak.multiplicity_widened_hi)],
             'weak_candidate_stress':'Both oxide and sulfide group-equal point gains nonpositive',
             'thermal_RT_records':40,'thermal_leakage_groups':21,
             'interpretation':'No independently verified novel universal failure factor. Weak shape signal failed robustness and chemistry stress.'}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    old=json.loads((ROOT/'experiments/shared_failure_v1/protocol.json').read_text())
    actual=hashlib.sha256((ROOT/'data/processed/unified/reported_rt_candidates.csv').read_bytes()).hexdigest()
    if old['input_sha256']!=actual:raise RuntimeError('Original analysis dataset changed')
    (OUT/'data_integrity.json').write_text(json.dumps({'unified_RT_input_sha256':actual,'unchanged_from_shared_failure_v1':True},indent=2))
    make_plot(a,s,t)
    lines=[]
    for r in bundle.itertuples():lines.append(f'| {r.panel} | {r.group_gain_dex:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |')
    stress=[]
    for r in s.itertuples():stress.append(f'| {r.family} | {r.mode} | {r.records} | {r.groups} | {r.group_gain_dex:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |')
    thermal=[]
    for r in t.itertuples():thermal.append(f'| {r.form} | {r.mode} | {r.group_gain_dex:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |')
    text=f'''# 第二轮因子搜索 · 2026-11-06

## 当前结果

**本轮没有确认新的普适失效因子。** 实际新增并检验8个化学—结构上下文候选；一条初筛弱阳性未通过候选数调整和整类材料留出反证。温度响应线使用既有物理作为基准，也没有获得明确的额外误差预警增益。

## 新颖性核查先行

检索发现已有正式研究 [A Descriptor for Non-Arrhenius Ion Transport Enables Design of Sulfide Superionic Conductors](https://onlinelibrary.wiley.com/doi/full/10.1002/anie.4940262)，提出Meyer–Neldel偏离表征非Arrhenius输运。因此本项目不把MND、活化能或Arrhenius曲率本身称为原创因子。

相对晶格偏差与近邻不一致的精确应用是否新颖仍未确认。材料OOD领域已有表征域覆盖和共同偏差研究；有限关键词检索未找到同样表述不能证明此前无人研究。检索与归类见`factor_round2_novelty_audit.csv`。

## 第一条线：化学近邻与结构近邻的偏离

数据为501条有效晶胞记录，426种组成、108个防泄漏组。新增候选：

1. 短平移尺度的方向比。
2. 最短平移相对原胞体积的归一化尺度。
3. 名义Li平均间距与最短晶格平移的比值。
4. 相对化学近邻的对数单位原子体积偏差。
5. 相对化学近邻的名义Li数密度偏差。
6. 相对化学近邻的晶格形状偏差。
7. 化学近邻和结构近邻集合的不重合程度。
8. 化学近邻在结构空间中的额外距离。

平移尺度按空间群点阵中心化处理，用整数半径3与5的有限枚举比较；501条均通过本次收敛检查，并有旋转和一个整数换基的测试。有限枚举并非任意极端晶胞下的全局最短向量证明。Bravais平移不是Li跳跃路径、离子扩散各向异性或真实势垒；这些候选也不能唯一分辨所有晶相。

每个近邻参考只用对应外层/内层训练数据，先按组成取中位几何，再取5个不同组成；结构距离的尺度只用训练参考的IQR。没有把测试标签用于定义近邻，也没有让重复来源记录占满近邻。内层OOF残差和外层验证完全沿用第一轮的嵌套结构。

比较基准已经包含第一轮的校准、组成覆盖、来源/温度、体积、名义Li数密度等信息。下面是8因子组合相对该基准的组等权MAE改善，正值为改善：

| 基础模型输入 | 8因子组合改善/dex | 条件性95%区间 |
|---|---:|---|
{chr(10).join(lines)}

每个候选的逐项结果、同维随机特征对照和AUROC见`experiments/contextual_factors_v2/`。所有主结果均未显示明确正的组等权增益。

## 弱线索及其反证

“相对化学近邻的晶格形状偏差”在组成基础模型面板中，三次划分的行平均改善都为正，组等权改善约 **{weak.group_gain_dex:+.4f}dex**；未调整的条件性95%区间为[{weak.lo95:+.4f}, {weak.hi95:+.4f}]。但将本轮16个单因子/面板比较纳入保守区间加宽后，为 **[{weak.multiplicity_widened_lo:+.4f}, {weak.multiplicity_widened_hi:+.4f}]**，仍含零；加入晶胞信息的基础模型中也未复现。

在看到初筛结果后，固定该候选及单变量噪声对照，再做整类留出并清除相联组成/DOI。这是追加的探索反证，不是独立封存确认：

| 留出家族 | 因子 | 测试记录 | 防泄漏组 | 组等权改善/dex | 条件性95%区间 |
|---|---|---:|---:|---:|---|
{chr(10).join(stress)}

选中候选在两类材料上的组平均增益均未保持正值。随机变量在其中一项压力测试中还会出现表面正增益，进一步说明不能把搜索后的局部阳性当作新规律。当前不将这个候选升级为已发现因子；其失败结果完整保留。

区间只描述固定OOF预测的组重采样不确定性。候选数加宽不能覆盖全部历史探索、训练选择和未知组内依赖，不构成严格独立确认或普适规律显著性证明。

## 第二条线：高温响应能否预警室温失效

筛出37个同组成/同DOI候选温度组，共40条室温记录、21个防泄漏组；每组至少3个308.15K以上的不同温度点。曲率只在至少4个高温点时计算。19个组同时具有至少4个高温点和至少50K跨度。

只用高温部分拟合表观活化能、分段斜率变化和二次/线性室温外推差；没有用该室温电导率构造因子。比较基准包括线性Arrhenius外推、外推杠杆和原模型预警信息；使用原嵌套内层残差训练，外层室温标签只评分。分别采用log(sigma*T)与log(sigma)两种拟合约定。

| 拟合约定 | 增加项 | 组等权改善/dex | 条件性95%区间 |
|---|---|---:|---|
{chr(10).join(thermal)}

当前没有获得明确正增益。这里利用额外高温实验信息，不等于从静态结构直接预测；跨温度是否同一样品、室温值是否原作者外推仍未确认。不能把40条视为40个独立材料，也不能把本试验当作对既有MND研究的复现或反驳。

## 下一轮的证据要求

候选要进入新发现名单，需要预先可获得的物理输入、超越覆盖/来源/噪声对照的组外增益、明确适用范围及跨体系反证，最后还要冻结后以新来源确认。当前晶胞几何代理不能代替原子通道、缺陷和多相信息；继续枚举类似表达式会加重选择偏差。后续优先方向是核验真实物相及原子位点/通道，逐个建立可反驳机制，而非宣布某个自定义指标无人发现。

复现：`python3 run_contextual_factors.py`、`python3 -m src.stress_contextual_factor`、`python3 -m src.thermal_failure_factors`、`python3 -m src.summarize_factor_round2`。原始文件与统一主表未修改。本轮探索结果仅本地保存。
'''
    (ROOT/'reports/factor_search_round2.md').write_text(text)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def make_plot(a,s,t):
    labels={'successive_minima_log_ratio':'Translation scale ratio','short_translation_volume_ratio':'Short translation / volume scale',
            'Li_spacing_over_short_translation':'Nominal Li spacing / translation',
            'chemical_reference_log_volume_shift':'Local volume deviation','chemical_reference_log_Li_density_shift':'Local Li-density deviation',
            'chemical_reference_log_shape_shift':'Local shape deviation','chemical_structural_neighbour_discordance':'Neighbour-set disagreement',
            'chemical_neighbour_structural_excess':'Structural-distance excess'}
    fig,ax=plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={'width_ratios':[1.3,1]})
    q=a[a.panel.eq('composition_matched_cell')&a.factor.str.startswith('single:')].sort_values('group_gain_dex')
    y=np.arange(len(q));x=q.group_gain_dex.to_numpy()
    ax[0].errorbar(x,y,xerr=np.vstack([x-q.multiplicity_widened_lo,q.multiplicity_widened_hi-x]),fmt='none',ecolor='#a6a6a6',capsize=2,label='Multiplicity-widened conditional interval')
    ax[0].errorbar(x,y,xerr=np.vstack([x-q.lo95,q.hi95-x]),fmt='o',color='#2366a0',capsize=3,label='Conditional 95% interval')
    ax[0].set_yticks(y,[labels[z.removeprefix('single:')] for z in q.factor],fontsize=8);ax[0].set_title('Composition model: eight candidate representations')
    handles,legend_labels=ax[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,fontsize=7,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2)
    v=s[s['mode'].eq('selected_shape')].copy();th=t[(t.form=='sigma_T')&t['mode'].eq('thermal_extra')].iloc[0]
    values=v.group_gain_dex.tolist()+[th.group_gain_dex];lo=v.lo95.tolist()+[th.lo95];hi=v.hi95.tolist()+[th.hi95]
    ax[1].errorbar(values,range(3),xerr=np.vstack([np.array(values)-lo,np.array(hi)-values]),fmt='o',capsize=3,color='#994d42')
    ax[1].set_yticks(range(3),['Shape: oxide held out','Shape: sulfide held out','High-T-only thermal extension'],fontsize=8);ax[1].set_title('Candidate stress tests')
    for v in ax:v.axvline(0,color='black',ls='--',lw=.8);v.grid(axis='x',alpha=.2);v.set_xlabel('Group-equal MAE gain over controls (dex)\nPositive = improvement',fontsize=9)
    fig.suptitle('Round2 factor search: no confirmed novel universal failure factor')
    fig.text(.5,.015,'Exploratory and conditional intervals; no pristine external confirmation. Bravais translations are not Li migration paths.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.12,1,.93]);fig.savefig(ROOT/'figures/factor_round2_search.png',dpi=170);plt.close(fig)

if __name__=='__main__':run()
