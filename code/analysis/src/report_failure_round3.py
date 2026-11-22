"""Report the positive provenance signal together with confounding and novelty limits."""
import json,os
import numpy as np
import pandas as pd
from .common import ROOT

def main():
    folder=ROOT/'experiments/failure_round3'
    metrics=pd.read_csv(folder/'metrics.csv').set_index('mode')
    sensitivity=pd.read_csv(folder/'provenance_sensitivity.csv').set_index('subset')
    risk=pd.read_csv(folder/'source_regime_descriptive.csv')
    audit=json.loads((folder/'audit_summary.json').read_text())
    ablation=pd.read_csv(folder/'provenance_ablation/metrics.csv')
    noise=pd.read_csv(folder/'noise3_followup/metrics.csv').set_index('mode')
    report='# 高温外推证据与共同预测错误：第三轮结果 · 2026-11-06\n\n'
    report+='**当前最值得继续的线索是测量来源信息对预测误差的解释力，尚未发现新的离子输运定律。** 形式电荷/异价混合代理未改善留出预测；跨来源的高温外推证据，在已有预测值、组成覆盖、来源和温度控制之外，提供了可复现的额外误差修正信号。\n\n'
    report+='**原文核查。** [Saha等2018年原始研究的作者稿](https://hal.science/hal-01778015/document)明确记载：α-Li4Zn(PO4)2的体相室温电导率约5.5×10⁻¹⁸ S/cm，是由200–375°C的Arrhenius拟合外推所得。其对应OBELiX记录5zv为5.55×10⁻¹⁸，当前主表未标明它是外推体相值。原文另给出不同的晶界与总电导值，不能混为同一目标。外推值并不因此被证明错误；模型与该值的差距也不能直接当作偏离了直接室温测量的证据。\n\n'
    report+='[Li2BaP2O7原论文摘要](https://link.springer.com/article/10.1007/s11581-014-1261-6)明确给出589–724 K的阻抗测量范围；当前未取得全文定位数据库1.60×10⁻¹⁷室温数值的推导。因此只标为室温标签来源待核实，不宣称已经证明其外推方法或载流子种类。两例的原文位置、证据等级和SHA256在`data/processed/failure_round3/primary_evidence_annotations.json`。\n\n'
    report+='**跨来源标记缺口。** 原开发集1389条中，47条、40种组成、25个防泄漏组，能按组成+DOI关联到另一来源中最低测量温度高于308.15 K的标记。相同组成/论文不保证同晶相或同物理样品，所以47条只是风险匹配，不是47条均经原文确认外推。逐条标记均保留`matched_exact_physical_sample_verified=False`。这也表明此前逐行排除已知高温外推记录，不能等同于所有剩余来源都是直接室温测量。\n\n'
    report+='这些记录中28/47（59.6%）满足前轮“三模型×三种子同方向超过1 dex”的共同失误条件，其余为233/1342（17.4%）。但标记组本来就偏向低电导率：观察标签按1 dex分带作事后诊断后，标记组加权的带内风险差从粗略42.2个百分点缩小到约7.9个百分点。后者仍不是因果效应或确认性显著性结果，不能把粗关联当成新规律。\n\n'
    report+='**嵌套检验。** 仍用1389条、798种组成、217个组成+DOI连通组；外层沿用既有三种子五折，内层三折重新生成Ridge/RF/XGBoost预测和误差目标。每次误差修正器只见外层训练记录的内层OOF误差；测试标签只评分。控制变量含三模型预测/分歧、全部组成比例、来源/化学大类、已知温度、组成近邻距离和未见元素比例。高温证据只从组成/DOI/最低测量温度读取，未读取测试电导率来构造特征；这属于额外实验来源信息辅助的误差诊断，不是静态结构独立预测。\n\n'
    report+='比较候选包括形式氧化态方差/电荷一致性/特定四面体氧化物异价混合代理，以及跨源高温标记、最低测量温度和逆温度外推距离。后者不接受测试电导率作为输入。相同维数的三噪声变量追加负对照后，原始模式预测逐条复算差异为0。\n\n'
    report+='| 增加项 | 全体组平均MAE改善/dex | 条件95%区间 |\n|---|---:|---|\n'
    for key,label,frame in [('charge','电荷/异价混合代理',metrics),('provenance','高温来源证据',metrics),('both','两类合并',metrics),('noise3','同维度三随机变量',noise)]:
        r=frame.loc[key];report+=f'| {label} | {r.group_gain_dex:+.4f} | [{r.conditional_lo95:+.4f}, {r.conditional_hi95:+.4f}] |\n'
    report+='\n全体修正后组平均MAE从约1.432降至1.363 dex。高温风险匹配的47条/25组内，从约2.976降至2.222 dex，改善约0.754 dex，条件95%区间约[0.388, 1.073]。这仍是很大的剩余误差，不等于问题已解决。无该标记的记录增益接近0。失效分类AUROC仅从约0.643到0.651，主要收益是误差幅度修正，不能称为高可靠的异常分类器。\n\n'
    report+='**反证和敏感性。**\n\n| 检验范围 | 组平均改善/dex | 条件95%区间 |\n|---|---:|---|\n'
    labels={'observed_above_minus12':'去掉观测logσ≤−12的极低值','observed_above_minus10':'去掉观测logσ≤−10的低值',
            'deduplicated_target_assertions':'合并相同组成/DOI/观测标签的来源断言','drop_5_most_favourable_groups':'移除增益最大的5组',
            'oxide':'氧化物子集','sulfide':'硫化物子集'}
    for key,label in labels.items():
        r=sensitivity.loc[key];report+=f'| {label} | {r.group_gain_dex:+.4f} | [{r.conditional_lo95:+.4f}, {r.conditional_hi95:+.4f}] |\n'
    report+='\n剔除极低标签或压缩重复来源后仍有正的开发集信号。移除最有利5组后增益变小，区间加宽至98.75%时包含0；硫化物子集也没有明确增益。上述为已看过结果后的敏感性检查，不是新的独立确认，也没有完成整类材料留出验证。\n\n'
    report+='温度消融显示，单独“存在高温证据”的二元标记已取得约0.069 dex改善；在此之上增加连续最低温度/逆温差，没有明确增益（约−0.0006 dex，区间含0）。因此当前不支持提出“误差随外推温距变化”的普适定量公式。\n\n'
    report+=f'共同误差也有重要负对照：完全不读取材料特征、仅输出各训练折标签中位数的恒定模型，在三种子下同样能产生{audit["same_target_constant_model_null_common_failures"]}条稳定同向大误差，而真实三模型共同错误为261条。共同目标、极端标签和向中心收缩足以制造共错现象；它本身不证明物理机制。\n\n'
    report+='**新颖性与结论边界。** 氧化态统计已用于[既有电解质描述符研究](https://pubs.rsc.org/en/content/articlehtml/2023/ee/d2ee03499a)，异价掺杂和载流子形成也已在[2018年LISICON/Meyer–Neldel研究](https://doi.org/10.1021/acs.chemmater.8b01504)中讨论。高温外推本身和原数据中的最低测量温度字段也不是本项目首次提出。当前新增的是这套公开数据上的逐条关联、原文证据和严格组外误差修正比较；其是否具有可发表的新颖性还需系统查新和独立数据。不能把它称为已发现的重大原创物理成果。\n\n'
    report+='这些置信区间是固定OOF结果的条件组bootstrap，未涵盖完整历史搜索、训练重拟合不确定性和候选选择。多数样品配对未原文确认，实际封存外部验证集仍为0。本轮最有根据的下一步是扩大原文测量条件核查，并用预先锁定的新来源检验测量来源特征是否继续有效，之后才尝试物理失效规律。\n\n'
    report+='复现：`experiments/feature_venv/bin/python -m src.failure_round3`、追加`--noise3-followup`、`python3 -m src.audit_failure_round3`、`experiments/feature_venv/bin/python -m src.ablate_provenance_round3`、`python3 -m src.curate_failure_round3_evidence`和`python3 -m src.report_failure_round3`。75项项目检查通过，包括特征不读取目标、逐层组成/DOI隔离、复算一致与原文证据等级检查。原始主表与第一轮数据冻结文件保持不变；本轮没有生产MD或新增理论电导率。\n'
    (ROOT/'reports/failure_round3_results.md').write_text(report)
    os.environ.setdefault('MPLCONFIGDIR',str(folder/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    names=['charge','provenance','both','noise7'];g=metrics.loc[names]
    axes[0].barh(names,g.group_gain_dex,color=['gray','tab:blue','tab:blue','gray'])
    axes[0].errorbar(g.group_gain_dex,np.arange(4),xerr=np.vstack([g.group_gain_dex-g.conditional_lo95,g.conditional_hi95-g.group_gain_dex]),fmt='none',ecolor='black',capsize=3)
    axes[0].axvline(0,color='black',linewidth=.8);axes[0].set(xlabel='Group-macro MAE improvement (dex)',title='Nested development validation; conditional 95% CI')
    axes[1].bar(np.arange(2)-.18,[1.43215,2.97621],.36,label='Controls')
    axes[1].bar(np.arange(2)+.18,[1.36277,2.22183],.36,label='+ source evidence')
    axes[1].set(xticks=[0,1],xticklabels=['All 217 groups','Flagged subset: 25 groups'],ylabel='Group-macro MAE (dex)',title='Residual correction; not external confirmation')
    axes[1].legend();fig.tight_layout();fig.savefig(folder/'round3_diagnostics.png',dpi=170);plt.close(fig)
    print('Wrote failure_round3_results.md and round3_diagnostics.png')

if __name__=='__main__':main()
