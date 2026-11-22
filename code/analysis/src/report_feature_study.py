"""Generate the executed milestone report/figure from frozen outputs."""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from .common import ROOT

def main():
    folder=ROOT/'experiments/feature_study_v1'
    s=json.loads((folder/'run_summary.json').read_text())
    metrics=pd.read_csv(folder/'metrics_mean.csv')
    pairs=pd.read_csv(folder/'paired_comparisons.csv')
    cases=pd.read_csv(folder/'shared_error_development_cases.csv')
    soap=json.loads((folder/'SOAP_extraction.json').read_text())
    report='# 数据冻结、RF/XGBoost与SOAP首轮结果 · 2026-11-06\n\n'
    report+=f'已完成真实SOAP提取和{s["fits"]}次固定参数拟合，生成{s["OOF_predictions"]:,}条留出预测。结果属于已查看开发数据上的内部验证；本轮没有确认新物理失效规律。\n\n'
    report+='**数据与划分。** 原始室温候选1393条；隔离4条已发现标签冲突/测量口径问题的记录后，开发集1389条、798种归一化组成、217个组成+DOI防泄漏组。原始主表不变，隔离理由逐条保留。这798是组成数，不是已确认独立物理样品数。开发集仍有温度和测量类型未完整核实的记录，不能称为全量原文验证数据。\n\n'
    report+='另保留1393条原口径的可比结果。两种口径分别按217/218个组重分折，不能把指标差值解释成清洗的因果效果。结构消融只在质量筛查后同时具有合格晶胞字段的497条、423种组成、107个组上进行。SOAP仅涉及先前已经选定的6种、5个文献组。\n\n'
    report+='固定3个种子17/42/2026，每次5折；同一比较的组成/结构/SOAP版本使用完全相同的记录与划分。训练折内拟合缺失值填补、缩放、空间群词表及SOAP PCA；无超参数搜索。所有重复来源留在同一防泄漏组，逐条预测不表示逐条独立实验。\n\n'
    report+='**大样本组成基线。** 下表为三个种子结果的均值，单位dex（log10 S/cm）。\n\n| 模型 | 按记录MAE | 按防泄漏组MAE |\n|---|---:|---:|\n'
    m=metrics[metrics.panel.eq('qualityscreened_RT_composition')].set_index('model')
    for name in ['median','Ridge','RF','XGBoost']:
        row=m.loc[name];report+=f'| {name} | {row.MAE_dex:.3f} | {row.group_macro_MAE_dex:.3f} |\n'
    report+='\nRF优于中位数基线，本轮XGBoost未显示优于RF。按组配对差异的条件bootstrap区间包含0，不能宣布两者存在已确认的普适优劣。\n\n'
    report+='**相同497条上的晶胞消融。**\n\n| 模型 | 组成MAE | 组成+晶胞/空间群MAE |\n|---|---:|---:|\n'
    for name in ['Ridge','RF','XGBoost']:
        a=metrics[metrics.panel.eq('matched_cell')&metrics.representation.eq('composition')&metrics.model.eq(name)].iloc[0]
        b=metrics[metrics.panel.eq('matched_cell')&metrics.representation.eq('composition_cell')&metrics.model.eq(name)].iloc[0]
        report+=f'| {name} | {a.MAE_dex:.3f} | {b.MAE_dex:.3f} |\n'
    report+='\n晶胞信息改善Ridge，但未改善RF/XGBoost。这是特定输入和模型下的结果，不能推出结构不重要。\n\n'
    report+='**SOAP已实际提取。** DScribe 2.1.2，Li为中心，周期边界，r_cut=5 Å、n_max=3、l_max=3、sigma=0.5 Å，outer位点平均，9种元素，共1512维。6种材料各生成3个整数占位候选，再按材料汇总均值及构型间标准差；18个构型不作为18种材料或18个独立标签。CFY与LLZO为有序输入，三个种子产生相同结构。两个Al硫化物采用5×1×1重复后满足整数化学计量，每个94原子。\n\n'
    report+='构型满足名义计量和近接排斥，但没有弛豫、能量加权或真实无序分布验证。对CIF中同一行的loop标签只做解析格式展开，不修改原始坐标文件；剩余晶系提示和来源哈希均记录。SOAP平移、旋转及2×2×2超胞检验实际运行，最大相对L2差异小于1e-6。\n\n'
    report+='**6种开发材料的预测。**\n\n| 模型 | 组成 | 组成+7项结构描述符 | 再加入SOAP |\n|---|---:|---:|---:|\n'
    for name in ['Ridge','RF','XGBoost']:
        values=[float(metrics.loc[metrics.panel.eq('SOAP_pilot')&metrics.model.eq(name)&metrics.representation.eq(rep),'MAE_dex'].iloc[0])
                for rep in ['composition','composition_structure','composition_structure_SOAP']]
        report+=f'| {name} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |\n'
    report+='\n本轮没有SOAP增益证据。Ridge+SOAP对留出的Al–Ge硫化物给出约35.6 dex的大误差；目标无关的事后覆盖诊断显示，该样本的SOAP PCA投影半径约为训练集最大半径的5.61倍。每折只有4–5个训练材料，1512维SOAP即使在训练折内降维也不足以支撑可靠外推。这个异常首先是模型/表示覆盖不足的警示，不是已确认物理机制。没有删除该结果、挑选更好的划分或事后调参替换原结果。\n\n'
    report+=f'**共同错误开发清单。** 本轮Ridge/RF/XGBoost三个模型、三个分组种子均同方向超过1 dex的记录有{len(cases)}条，涉及{cases.composition_id.nunique()}种组成、{cases.leakage_group_id.nunique()}个防泄漏组。它们与此前“四模型共同错误”采用不同定义，不能直接比较计数。共同使用观测标签会导致误差依赖，且极端标签与训练范围收缩也能制造共同错误；清单只是后续核查入口。\n\n'
    report+='**独立验证。** 已保存外部验证资格规则与已查看记录/文献注册表，包括之前研究过的2026补充实验和文献，防止把它们重新称为盲测。当前实际锁定的独立外部样本数仍为0；在选定外部候选身份、确认无泄漏并冻结预测前，不读取其电导率标签。\n\n'
    report+=f'**计算与下一步。** 本轮模型约用{s["wall_seconds"]:.1f}秒、峰值常驻内存约{s["peak_resident_memory_MiB_macos"]:.0f} MiB。68项项目检查通过。下一步优先扩大原文核实的结构/标签对应，核查共同错误案例的测量口径及训练覆盖，完成LGPS弛豫与参考物理验证，再决定长MD投入。本轮没有新增生产MD或理论电导率。\n\n'
    report+='复现：`python3 run_feature_study.py`。协议`experiments/feature_study_v1/protocol.json`在首次模型比较前保存；完整参数、环境、折成员、拟合/PCA审计、每条OOF预测、条件配对区间、SOAP构型与覆盖诊断均在相应目录。独立Python3.12特征环境不改写原Python3.14分析环境或旧MLIP环境。\n'
    (ROOT/'reports/feature_study_milestone1.md').write_text(report)
    os.environ.setdefault('MPLCONFIGDIR',str(folder/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    order=['median','Ridge','RF','XGBoost'];x=np.arange(4)
    axes[0].bar(x-.18,m.loc[order,'MAE_dex'],.36,label='Record mean')
    axes[0].bar(x+.18,m.loc[order,'group_macro_MAE_dex'],.36,label='Group mean')
    axes[0].set(xticks=x,xticklabels=order,ylabel='MAE (dex)',title='1,389 development records / 217 groups');axes[0].legend(fontsize=8)
    for j,rep in enumerate(['composition','composition_structure','composition_structure_SOAP']):
        q=metrics[metrics.panel.eq('SOAP_pilot')&metrics.representation.eq(rep)].set_index('model')
        axes[1].bar(np.arange(3)+(j-1)*.25,q.loc[['Ridge','RF','XGBoost'],'MAE_dex'],.25,label=rep)
    axes[1].set(xticks=np.arange(3),xticklabels=['Ridge','RF','XGBoost'],ylabel='MAE (dex)',title='SOAP pilot: 6 materials / 5 groups')
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(folder/'feature_study_overview.png',dpi=170);plt.close(fig)
    print('Wrote reports/feature_study_milestone1.md and feature_study_overview.png')

if __name__=='__main__':main()
