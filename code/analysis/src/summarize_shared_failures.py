"""Auditable summaries of the nested shared-error study; no model selection."""
from pathlib import Path
import os,json
import hashlib,importlib.metadata
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'experiments/mplconfig'))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT
from .shared_failures import OUT,MODELS,BOOT

def bootstrap_group(values):
    a=np.asarray(values,float);rng=np.random.default_rng(20261105)
    b=a[rng.integers(0,len(a),size=(BOOT,len(a)))].mean(axis=1)
    return float(a.mean()),*map(float,np.quantile(b,[.025,.975]))

def paired_gain(frame,base,plus):
    gain=abs(frame.observed-frame[base])-abs(frame.observed-frame[plus])
    g=frame.assign(gain=gain).groupby('leakage_group_id').gain.mean()
    mean,lo,hi=bootstrap_group(g)
    return {'row_gain_dex':float(gain.mean()),'group_gain_dex':mean,'lo95':lo,'hi95':hi,'n_groups':len(g)}

def auc(y,p,w=None):return float(roc_auc_score(y,p,sample_weight=w)) if len(np.unique(y))==2 else np.nan

def run():
    files=OUT/'folds'
    a=pd.concat([pd.read_csv(f) for f in sorted(files.glob('*_predictions.csv'))],ignore_index=True)
    m=pd.concat([pd.read_csv(f) for f in sorted(files.glob('*_meta.csv'))],ignore_index=True)
    d=pd.read_csv(OUT/'analysis_input_and_features.csv',keep_default_na=False)
    a.to_csv(OUT/'outer_predictions.csv',index=False);m.to_csv(OUT/'outer_error_forecasts.csv',index=False)
    metrics=[]
    for (panel,seed,model),g in a.groupby(['panel','seed','model']):
        gm=g.assign(abs_error=g.residual.abs()).groupby('leakage_group_id').abs_error.mean()
        metrics.append({'panel':panel,'seed':seed,'model':model,'n':len(g),'row_MAE_dex':g.residual.abs().mean(),
                        'group_MAE_dex':gm.mean(),'median_signed_error_dex':g.residual.median()})
    pd.DataFrame(metrics).to_csv(OUT/'model_metrics.csv',index=False)
    consensus_rows=[];correlations=[]
    for (panel,seed),g in a.groupby(['panel','seed']):
        p=g.pivot(index=['record_id','leakage_group_id','observed'],columns='model',values='predicted')
        e=p.index.get_level_values('observed').to_numpy()[:,None]-p[MODELS].to_numpy()
        corr=np.corrcoef(e,rowvar=False)
        for i,x in enumerate(MODELS):
            for j,z in enumerate(MODELS):correlations.append({'panel':panel,'seed':seed,'model_a':x,'model_b':z,'residual_Pearson_r':corr[i,j]})
        for j,(rid,group,y) in enumerate(p.index):
            direction=1 if e[j].min()>1 else -1 if e[j].max()<-1 else 0
            consensus_rows.append({'panel':panel,'seed':seed,'record_id':rid,'leakage_group_id':group,'observed':y,
                                   'shared_failure_direction':direction,'median_residual':float(np.median(e[j])),
                                   'min_residual':float(e[j].min()),'max_residual':float(e[j].max()),
                                   'model_disagreement_dex':float(np.std(p.iloc[j][MODELS].to_numpy(float)))})
    c=pd.DataFrame(consensus_rows)
    c.to_csv(OUT/'shared_failures_by_partition.csv',index=False)
    pd.DataFrame(correlations).to_csv(OUT/'residual_correlations.csv',index=False)
    prevalence=[]
    for (panel,seed),g in c.groupby(['panel','seed']):
        bad=g.shared_failure_direction.ne(0)
        clustered=g.assign(bad=bad).groupby('leakage_group_id').bad.mean()
        prevalence.append({'panel':panel,'seed':seed,'n_records':len(g),'shared_failure_records':int(bad.sum()),
                           'shared_failure_rate':float(bad.mean()),'group_equal_failure_rate':float(clustered.mean()),
                           'shared_underprediction':int(g.shared_failure_direction.eq(1).sum()),
                           'shared_overprediction':int(g.shared_failure_direction.eq(-1).sum()),
                           'shared_failure_with_low_disagreement_le_0.3dex':int((bad&g.model_disagreement_dex.le(.3)).sum())})
    pd.DataFrame(prevalence).to_csv(OUT/'failure_prevalence.csv',index=False)
    stable=[];sens=[]
    for panel,g in c.groupby('panel'):
        if g.seed.nunique()!=3:continue
        for threshold in [.5,1.,1.5]:
            for rid,h in g.groupby('record_id'):
                assert len(h)==3
                direction=1 if h.min_residual.min()>threshold else -1 if h.max_residual.max()<-threshold else 0
                if direction and threshold==1:
                    stable.append({'panel':panel,'record_id':rid,'leakage_group_id':h.leakage_group_id.iloc[0],
                                   'stable_direction':direction,'observed':h.observed.iloc[0],
                                   'median_error_across_models_and_partitions':float(h.median_residual.median())})
            count=sum((h.min_residual.min()>threshold) or (h.max_residual.max()<-threshold) for _,h in g.groupby('record_id'))
            sens.append({'panel':panel,'threshold_dex':threshold,'stable_shared_failure_records':int(count)})
    stable=pd.DataFrame(stable).merge(d.drop(columns=['leakage_group_id']),on='record_id',how='left',validate='many_to_one')
    stable.to_csv(OUT/'stable_failure_cases.csv',index=False)
    pd.DataFrame(sens).to_csv(OUT/'threshold_sensitivity.csv',index=False)
    pred_metrics=[]
    for (panel,seed,mode),g in m.groupby(['panel','seed','mode']):
        groupcounts=g.leakage_group_id.map(g.leakage_group_id.value_counts()).to_numpy(float)
        w=1/groupcounts
        delta=paired_gain(g,'base_ensemble_prediction','corrected_prediction')
        pred_metrics.append({'panel':panel,'seed':seed,'mode':mode,**delta,
                             'row_AUROC':auc(g.true_shared_failure,g.predicted_failure_probability),
                             'group_weighted_AUROC':auc(g.true_shared_failure,g.predicted_failure_probability,w),
                             'row_average_precision':average_precision_score(g.true_shared_failure,g.predicted_failure_probability),
                             'group_weighted_average_precision':average_precision_score(g.true_shared_failure,g.predicted_failure_probability,sample_weight=w),
                             'OOF_residual_forecast_rank_correlation':float(spearmanr(g.true_ensemble_residual,g.predicted_residual).statistic)})
    pd.DataFrame(pred_metrics).to_csv(OUT/'error_forecast_metrics.csv',index=False)
    p=m.pivot(index=['panel','seed','record_id','leakage_group_id','observed'],columns='mode',values='corrected_prediction').reset_index()
    increments=[]
    for panel,g in p.groupby('panel'):
        for comparator in ['controls','controls_noise']:
            increments.append({'panel':panel,'comparison':'controls_physical_vs_'+comparator,
                               **paired_gain(g,comparator,'controls_physical')})
    increments=pd.DataFrame(increments);increments.to_csv(OUT/'physical_increment.csv',index=False)
    # Matched-input ablation compares exactly the same held-out rows and folds.
    matched=[]
    for model in MODELS:
        lhs=a[a.panel.eq('composition_matched_cell')&a.model.eq(model)]
        rhs=a[a.panel.eq('composition_cell')&a.model.eq(model)]
        g=lhs.merge(rhs,on=['seed','outer_fold','record_id','leakage_group_id','observed'],suffixes=('_composition','_cell'),validate='one_to_one')
        assert len(g)==501*3
        g['composition']=g.predicted_composition;g['cell']=g.predicted_cell
        matched.append({'model':model,**paired_gain(g,'composition','cell')})
    pd.DataFrame(matched).to_csv(OUT/'matched_cell_increment.csv',index=False)
    # Retrospective strata are descriptions, never predictors or discovery tests.
    desc=c[c.panel.eq('composition')].merge(d[['record_id','chemistry_class','dataset','measurement_temperature_K','retrospective_cross_source_discrepancy']],on='record_id')
    desc['T_status']=np.where(desc.measurement_temperature_K.ne(''),'numeric_T','RT_claim_only')
    desc['observed_band_retrospective']=pd.cut(desc.observed,[-np.inf,-10,-6,-3,np.inf]).astype(str)
    strata=[]
    for column in ['chemistry_class','dataset','T_status','retrospective_cross_source_discrepancy','observed_band_retrospective']:
        for value,g in desc.groupby(column):
            b=g.shared_failure_direction.ne(0)
            strata.append({'stratification':column,'value':value,'unique_source_records':g.record_id.nunique(),
                           'groups':g.leakage_group_id.nunique(),'row_shared_failure_rate':float(b.mean()),
                           'scope':'retrospective, no causal or prospective-rule claim'})
    pd.DataFrame(strata).to_csv(OUT/'retrospective_strata.csv',index=False)
    # Explicitly triaged examples; not selected as confirmatory discoveries.
    cases=[]
    examples={'liion:24':('known phase positive-control candidate','Original paper identifies tetragonal LLZO. Check same-row phase-aware ablation; known phase effect, not novel.'),
              'liion:103':('mixture/composition encoding audit','Primary publisher abstract describes LiI-Li3PO4 mixtures; nominal database formula requires original full-text mapping, not automatic correction.'),
              'mchaffie:0003':('cross-source label audit','Same nominal composition and DOI have 1e-7,2e-6,2.4e-5 S/cm in three sources; temperature/component/sample equivalence unresolved.')}
    for rid,(category,note) in examples.items():
        row=d[d.record_id.eq(rid)].iloc[0];hit=stable[stable.panel.eq('composition')&stable.record_id.eq(rid)]
        cases.append({'record_id':rid,'formula':row.formula_raw,'doi':row.doi_normalized,'observed_log10_sigma':row.log10_sigma_S_cm,
                      'stable_error_dex':hit.median_error_across_models_and_partitions.iloc[0] if len(hit) else np.nan,
                      'review_category':category,'interpretation':note})
    pd.DataFrame(cases).to_csv(OUT/'primary_case_triage.csv',index=False)
    refs=[
      {'doi':'10.1038/s43246-024-00731-w','title':'Probing out-of-distribution generalization in machine learning for materials','year':2025,
       'url':'https://www.nature.com/articles/s43246-024-00731-w','evidence':'Publisher article: systematic cross-model biases and representational domain coverage already studied','implication':'Shared model bias alone is not novel.'},
      {'doi':'10.1038/s41524-025-01808-x','title':'Known Unknowns: Out-of-Distribution Property Prediction in Materials and Molecules','year':2025,
       'url':'https://www.nature.com/articles/s41524-025-01808-x','evidence':'Publisher article distinguishes output-range extrapolation from input-domain extrapolation','implication':'Separate low/high target shrinkage from new physics.'},
      {'doi':'10.1038/s41524-022-00951-z','title':'A database of experimentally measured lithium solid electrolyte conductivities evaluated with machine learning','year':2023,
       'url':'https://www.nature.com/articles/s41524-022-00951-z','evidence':'Publisher article describes mixed bulk/total labels, heterogeneous preparation, sparse extremes','implication':'Observed conditions are incomplete; source and label-range effects are competing explanations.'},
      {'doi':'10.1016/j.jssc.2009.05.020','title':'Synthesis and structure analysis of tetragonal Li7La3Zr2O12 with the garnet-related type structure','year':2009,
       'url':'https://www.sciencedirect.com/science/article/pii/S002245960900228X','evidence':'Primary publisher abstract identifies tetragonal phase and SG142','implication':'Known phase distinction for case review; no new mechanism claimed.'},
      {'doi':'10.1007/s11581-008-0252-x','title':'Conductivity studies and ion transport mechanism in LiI-Li3PO4 solid electrolyte','year':2009,
       'url':'https://link.springer.com/article/10.1007/s11581-008-0252-x','evidence':'Primary publisher abstract identifies sintered mixtures; full text not accessed','implication':'Check correspondence between mixture and nominal database formula.'}]
    pd.DataFrame(refs).to_csv(ROOT/'reports/shared_failure_literature.csv',index=False)
    # Candidate temperature groups are a feasibility inventory, not verified
    # same-sample curves or evidence for non-Arrhenius behavior.
    source=pd.read_csv(ROOT/'data/processed/unified/measurement_records.csv',keep_default_na=False)
    li=source[source.dataset.eq('liion')&source.eligible_primary_clean_numeric].copy()
    li['temperature_K_numeric']=pd.to_numeric(li.measurement_temperature_K)
    temperature_groups=[]
    for (comp,doi),g in li.groupby(['composition_id','doi_normalized']):
        nt=g.temperature_K_numeric.nunique()
        if nt<3:continue
        rt=g.temperature_K_numeric.between(288.15,308.15)
        temperature_groups.append({'composition_id':comp,'doi':doi,'formula':g.formula_raw.iloc[0],
             'records':len(g),'unique_T':nt,'Tmin_K':g.temperature_K_numeric.min(),'Tmax_K':g.temperature_K_numeric.max(),
             'has_RT':bool(rt.any()),'RT_ids':';'.join(g.loc[rt,'record_id']),
             'same_sample_verified':False,'direct_RT_vs_extrapolated_verified':False})
    pd.DataFrame(temperature_groups).to_csv(OUT/'potential_temperature_series.csv',index=False)
    env={'versions':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','threadpoolctl','matplotlib']},
         'code_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['src/shared_failures.py','src/shared_failure_extensions.py','src/summarize_shared_failures.py','run_shared_failure_study.py']},
         'inner_trace_export_added_after_initial_run':True,'outer_predictions_identical_after_trace_export_rerun':True}
    (OUT/'environment_and_code.json').write_text(json.dumps(env,indent=2))
    make_figures(pd.DataFrame(prevalence),increments,pd.DataFrame(correlations),pd.DataFrame(matched))
    summary={}
    for panel in ['composition','composition_matched_cell','composition_cell']:
        z=stable[stable.panel.eq(panel)]
        summary[panel]={'stable_records':len(z),'stable_compositions':int(z.composition_id.nunique()),'stable_leakage_groups':int(z.leakage_group_id.nunique())}
    summary['primary_physical_increment']=increments[(increments.panel.eq('composition'))&increments.comparison.eq('controls_physical_vs_controls')].iloc[0].to_dict()
    summary['potential_temperature_groups']=len(temperature_groups)
    summary['temperature_groups_with_RT']=int(pd.DataFrame(temperature_groups).has_RT.sum())
    summary['interpretation']='Shared failures exist; no independently confirmed universal physical failure law. Physical increment is uncertain and cross-family pressure tests are separate stress tests.'
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    write_report(summary,pd.DataFrame(prevalence),increments,pd.DataFrame(pred_metrics),pd.DataFrame(matched),stable)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('matched ablation',pd.DataFrame(matched).to_string(index=False))
    return summary

def make_figures(prevalence,increments,corr,matched):
    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    names=['composition','composition_matched_cell','composition_cell','composition_target_permuted_control']
    short=['Composition\n1393','Matched composition\n501','Composition+cell\n501','Shuffled target\n1393']
    for i,name in enumerate(names):
        z=prevalence[prevalence.panel.eq(name)]
        axes[0].scatter(np.full(len(z),i),z.shared_failure_rate*100,color='#23649a' if 'permuted' not in name else '#ae5142',s=28)
    axes[0].set_xticks(range(4),short,fontsize=8);axes[0].set_ylabel('All four models same-direction >1 dex error (%)')
    axes[0].set_title('Common errors are not sufficient evidence')
    x=corr[corr.panel.eq('composition')].groupby(['model_a','model_b']).residual_Pearson_r.mean().unstack().reindex(index=MODELS,columns=MODELS)
    im=axes[1].imshow(x.to_numpy(),vmin=0,vmax=1,cmap='Blues');axes[1].set_xticks(range(4),MODELS,rotation=35,ha='right',fontsize=8);axes[1].set_yticks(range(4),MODELS,fontsize=8)
    for i in range(4):
        for j in range(4):axes[1].text(j,i,f'{x.iloc[i,j]:.2f}',ha='center',va='center',color='white' if x.iloc[i,j]>.7 else 'black',fontsize=8)
    axes[1].set_title('Residual correlations (descriptive)')
    rows=increments[increments.comparison.eq('controls_physical_vs_controls')&increments.panel.isin(names)].set_index('panel').loc[names]
    gain=rows.group_gain_dex.to_numpy();axes[2].errorbar(gain,np.arange(len(rows)),xerr=np.vstack([gain-rows.lo95.to_numpy(),rows.hi95.to_numpy()-gain]),fmt='o',capsize=3,color='#226b50')
    axes[2].set_yticks(range(4),short,fontsize=8);axes[2].axvline(0,color='black',ls='--',lw=.8)
    axes[2].set_xlabel('Physical vs control error-corrector MAE gain (dex)\nGroup equal; positive is improvement')
    axes[2].set_title('Incremental error prediction remains uncertain')
    fig.suptitle('Shared-failure study: nested grouped out-of-fold evaluation')
    from matplotlib.ticker import MaxNLocator
    axes[2].xaxis.set_major_locator(MaxNLocator(5));axes[2].tick_params(axis='x',labelsize=8)
    axes[2].set_xlabel('Physical vs control error-corrector MAE gain (dex)\nGroup equal; positive is improvement',fontsize=9)
    fig.text(.5,.015,'Intervals are conditional cluster bootstraps, not post-selection confirmation. Shuffled targets are a diagnostic, not a formal permutation test.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(ROOT/'figures/shared_failure_diagnostics.png',dpi=170);plt.close(fig)

def write_report(summary,prevalence,increment,forecast,matched,stable):
    sf=summary['composition'];primary=summary['primary_physical_increment']
    lines=[]
    for panel in ['composition','composition_matched_cell','composition_cell','composition_target_permuted_control']:
        z=prevalence[prevalence.panel.eq(panel)]
        lines.append(f"| {panel} | {int(z.n_records.iloc[0])} | {int(z.shared_failure_records.min())}–{int(z.shared_failure_records.max())} | {z.shared_failure_rate.min():.1%}–{z.shared_failure_rate.max():.1%} |")
    physical_lines=[]
    for r in increment[increment.comparison.eq('controls_physical_vs_controls')].itertuples():
        physical_lines.append(f'| {r.panel} | {r.row_gain_dex:+.4f} | {r.group_gain_dex:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |')
    matched_lines=[]
    for r in matched.itertuples():matched_lines.append(f'| {r.model} | {r.group_gain_dex:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |')
    auc_lines=[]
    for mode in ['controls','controls_physical','controls_noise']:
        z=forecast[forecast.panel.eq('composition')&forecast['mode'].eq(mode)]
        auc_lines.append(f'| {mode} | {z.row_AUROC.mean():.3f} | {z.group_weighted_AUROC.mean():.3f} |')
    text=f'''# 实验电导率预测中的系统性共同失效：第一轮实证研究

## 当前结论

**观察到跨四类算法、三个组成/文献分组划分重复的同向错误；尚未发现经独立确认的普适物理失效规律。**

组成模型面板中，稳定共同失效有 **{sf['stable_records']}条来源记录、{sf['stable_compositions']}种组成、{sf['stable_leakage_groups']}个防泄漏组**。定义为四个模型在三个不同分组划分中，全部同向偏离实验值超过1dex，即至少10倍；这不是{sf['stable_records']}个独立材料。

## 实际执行

- 数据：1393条室温候选；另有501条通过晶胞/组成一致性检查的晶胞元数据记录。未加入未核实Laskowski或高温外推标记记录。多数bulk/total及直接测量/外推状态仍未知。
- 模型：Ridge、RBF-SVR、随机森林、梯度提升树，参数固定，无超参数搜索。所有模型共享数据与部分输入，不是四次独立物理实验。
- 分组：3个随机种子，每次5个外层留出组；共享组成或任一DOI的传递连通组不会跨训练/验证。各外层训练集内再做3折分组预测，产生训练错误预警器所需的残差/共同失效标签。
- 误差预警：用内层OOF残差训练，外层标签只用于评分。控制模型包括基础模型预测、模型分歧、训练组成覆盖距离、未见元素比例、粗化学类别、来源和已知温度等；物理候选增加组成代理、单位原子体积、名义Li数密度及有限CIF占位代理。
- 对照：同维随机噪声特征；置乱目标后重新拟合完整嵌套流程；501条相同记录和相同划分上的组成/组成+晶胞消融；另外整类留出氧化物、硫化物、卤化物并清除相联来源。

## 共同失效的规模

| 面板 | 每次记录数 | 四模型共同失效记录数 | 每次占比 |
|---|---:|---:|---:|
{chr(10).join(lines)}

随机置乱目标后仍可产生大量共同错误与高残差相关。残差共享同一真实标签，且模型都可能收缩到训练标签中心；这些现象本身不能作为物理机制证据。置乱对照破坏了原数据的组内标签依赖，只是机制排查的诊断，不是正式的可交换置换显著性检验。

## 能否事先预测误差

下表为“增加物理候选指标”相对“只用校准、覆盖和来源等控制信息”的外层误差修正增益；正值表示MAE下降。组等权对每个防泄漏组先求均值，再跨组平均；不同随机种子联合保留在组内，未把三次划分当作三份独立数据。

| 面板 | 行等权MAE改善/dex | 组等权MAE改善/dex | 条件性组bootstrap95%区间 |
|---|---:|---:|---|
{chr(10).join(physical_lines)}

组成面板的组等权增益约{primary['group_gain_dex']:+.4f}dex，区间[{primary['lo95']:+.4f}, {primary['hi95']:+.4f}]。该区间不能支持明确正增益。区间只描述固定OOF预测下的组重采样不确定性，未包含全部模型选择与探索历史，不作为普适定律或确认性显著性。

失败预警的AUROC、平均精度、逐种子结果及随机特征对照见`error_forecast_metrics.csv`。物理增量不等同于因果解释；组成派生因子没有增加独立信息，CIF部分占位行比例也不是晶体无序熵。已有训练后的预测分布或组成距离只能解释数据覆盖，不能自动解释迁移机制。

组成面板的错误预警能力（三次划分均值）：

| 预警模型 | 行等权AUROC | 组加权AUROC |
|---|---:|---:|
{chr(10).join(auc_lines)}

预警分类器使用类别权重，输出仅作为区分失效风险的分数，未进行概率校准，不能直接解释成真实失败概率。氧化物整类留出的次级压力测试出现约+0.063dex的组等权物理增益，但硫化物与卤化物上没有一致支持；该结果尚不满足跨体系规律的要求。

## 相同501条记录上的晶胞信息消融

下表是组成+晶胞/空间群相对组成模型的组等权MAE改善；两种模型的每个外层和内层划分完全相同。

| 模型 | 加入晶胞信息的组等权改善/dex | 条件性95%区间 |
|---|---:|---|
{chr(10).join(matched_lines)}

同一501条记录上，跨四模型和三次划分的稳定共同失效从{summary['composition_matched_cell']['stable_records']}条变为{summary['composition_cell']['stable_records']}条；新增结构信息对模型的作用并不一致。不能通过1393条组成模型与501条晶胞模型的非配对误差直接比较结构的价值。

## 已知物理条件与数据问题的具体入口

1. 四方LLZO：`liion:24/775`稳定被高估。原论文明确是四方相SG142，适合用作“模型是否恢复已知物相差异”的正对照；这项物相知识已发表，不能称为新发现。对应的OBELiX记录`wyu`有晶胞信息，配对预测可在逐条OOF表中核查。[原论文](https://www.sciencedirect.com/science/article/pii/S002245960900228X)。
2. `liion:103`，名义式LiP0.9I0.1O2.7，稳定被低估。原出版页面描述的是LiI–Li3PO4烧结混合物；数据库名义式与实验混合比例/相组成的对应需读全文核实。当前仅访问原摘要，不自动更改配方，也不把异常直接归因于新传输机制。[原论文](https://link.springer.com/article/10.1007/s11581-008-0252-x)。
3. Li4B7O12Cl：同一DOI下，三个数据源分别给出1e-7、2e-6、2.4e-5 S/cm。Caltech条目为共同低估案例。测量温度、bulk/total、晶相或样品对应尚未逐条确认，不能用它直接支持普适物理失效规律。各原值均保留。

## 新颖性与反证边界

材料领域已有跨模型系统偏差和输入表征域覆盖的研究，见[Li等，Communications Materials2025](https://www.nature.com/articles/s43246-024-00731-w)；输出数值范围的外推与输入域外推也已有区分，见[Segal等，npj Computational Materials2025](https://www.nature.com/articles/s41524-025-01808-x)。[Hargreaves等2023](https://www.nature.com/articles/s41524-022-00951-z)已经讨论bulk/total混用、实验制备异质性与稀少极端标签的不确定性。本轮不能把这些已知问题重新包装为新物理发现。

当前剩余问题是：在逐条核验相、测量定义、温度和样品后，是否仍存在能在未见文献/未见材料家族中预警错误方向的具体物理条件。缺失元数据尚不能由统计控制消除。共同失败不证明静态原子结构本身不充分，本轮晶胞面板也不等价于完整原子结构模型。

后续有明确的数据入口：LiIon中找到{summary['potential_temperature_groups']}个同组成+同DOI、至少三个不同温度的候选组，其中{summary['temperature_groups_with_RT']}个含室温点。尚未证实它们对应同一样品或直接测得的室温值，不能直接称作{summary['potential_temperature_groups']}条已验证传输曲线。下一步应先核验这些候选组，再检验由高温部分独立提取的传输曲率/相变指标能否预测室温模型误差；不得把包含同一室温标签的两个残差相关当作物理证据。

## 复现与文件

`python3 run_shared_failure_study.py --extensions --summarize`复现核心嵌套实验、配对消融、整类留出和汇总，完成折有缓存。训练前配置在`protocol.json`；输入快照、逐条外层预测、每个外层训练集的内层OOF残差/共同失效训练目标、内层/外层成员、误差预警、候选清单及组bootstrap指标均在`experiments/shared_failure_v1/`。配对消融和整类留出另有协议JSON，记录其在核心结果查看后的追加时间，不伪装为新的独立封存数据。图见`figures/shared_failure_diagnostics.png`。所有原始文件和统一主表未改写。
'''
    (ROOT/'reports/shared_failure_study.md').write_text(text)

if __name__=='__main__':run()
