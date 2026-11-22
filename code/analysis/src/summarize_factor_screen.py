"""Compare the frozen screen and explicit structural-metadata sensitivity."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT

def run():
    p=ROOT/'experiments/factor_mining_v1'
    s=ROOT/'experiments/factor_mining_v1_cell_formula_checked'
    raw=pd.read_csv(p/'factor_screen.csv');checked=pd.read_csv(s/'factor_screen.csv')
    rf=raw[raw.baseline.eq('composition_RF')].copy()
    scientific=rf[~rf.is_negative_control]
    positive=scientific[scientific.conditional_group_bootstrap_lo95.gt(0)]
    result={'scientific_factors_screened':len(scientific),'scientific_factors_with_positive_lower_conditional_CI':len(positive),
            'statement':'No robust positive increment over composition RF identified in this pilot; not a proof of no physical role.',
            'cell_consistency_flagged_record':'obelix:r5y','cell_records_original':502,'cell_records_sensitivity':501,
            'confirmation':'none; exploratory, post-selection uncertainty not controlled'}
    (p/'interpretation_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    labels={'Li_atomic_fraction':'Li fraction','Li_to_anion_proxy_ratio':'Li/anion proxy',
            'nonLi_cation_composition_entropy':'Non-Li cation entropy proxy',
            'all_element_composition_entropy':'Elemental entropy proxy','n_elements':'Element count',
            'oxygen_atomic_fraction':'O fraction','sulfur_atomic_fraction':'S fraction',
            'halogen_atomic_fraction':'Halogen fraction','volume_per_nominal_atom_A3':'Volume / nominal atom',
            'nominal_Li_number_density_A3_inv':'Nominal Li number density','negative_control_noise':'Random-noise control'}
    fig,axes=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1.25,1]})
    c=rf[rf.panel.eq('composition')].sort_values('group_weighted_gain_dex')
    y=np.arange(len(c));gain=c.group_weighted_gain_dex.to_numpy()
    axes[0].errorbar(gain,y,xerr=np.vstack([gain-c.conditional_group_bootstrap_lo95.to_numpy(),c.conditional_group_bootstrap_hi95.to_numpy()-gain]),fmt='o',capsize=3,color='#2463a6')
    axes[0].set_yticks(y,[labels[x] for x in c.factor]);axes[0].set_title('Composition panel: 1,384-1,393 records')
    cell=rf[rf.panel.eq('cell_metadata')].set_index('factor')
    other=checked[checked.baseline.eq('composition_RF')].set_index('factor')
    keys=list(cell.index)
    for frame,offset,color,label in [(cell,-.10,'#929292','Original: 502'),(other,.10,'#d5752e','Formula checked: 501')]:
        t=frame.loc[keys];g=t.group_weighted_gain_dex.to_numpy()
        axes[1].errorbar(g,np.arange(len(keys))+offset,xerr=np.vstack([g-t.conditional_group_bootstrap_lo95.to_numpy(),t.conditional_group_bootstrap_hi95.to_numpy()-g]),fmt='o',capsize=3,color=color,label=label)
    axes[1].set_yticks(np.arange(len(keys)),[labels[x] for x in keys]);axes[1].set_title('Cell metadata sensitivity');axes[1].legend(fontsize=8)
    for ax in axes:
        ax.axvline(0,color='black',linestyle='--',linewidth=.8);ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('Group-weighted MAE gain over composition RF (dex)\nPositive = lower error')
        ax.tick_params(axis='y',labelsize=8)
    fig.suptitle('Exploratory factor mining: grouped out-of-fold incremental value')
    fig.text(.5,.015,'Conditional 95% cluster-bootstrap intervals; no adjustment for selecting factors. No independent confirmation.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(ROOT/'figures/factor_screen_incremental_value.png',dpi=170);plt.close(fig)
    text='''# 因子挖掘：当前结论与下一步判据

可以借鉴量化研究的因子库、Rank IC、中性化、增量回测、分组验证和负对照流程。科学成果还需要文献新颖性、可证伪解释与独立证据。

实际完成：固定10个科学指标，两个面板分别加入随机噪声；1393条室温候选、502条晶胞元数据记录；5折按组成+DOI传递连通组隔离。每个指标分别比较控制变量Ridge与组成随机森林，不搜索参数或划分。

本轮10个科学指标中，没有指标在组成RF基线上获得下限为正的条件性组bootstrap95%增益区间。因此目前没有筛出可升级为稳定增量信号的指标；这些区间并未控制选择偏差，不能将其他情况下的正区间直接当作确认。

两个具体例子：

- 硫原子分数的原始Rank IC约0.303，按粗化学类别、来源和已知温度拟合后的OOF残差Rank IC约-0.039。加入组成RF的组等权MAE改善约-0.0008dex。原始相关性没有在本试验中体现额外预测价值。
- 元素种类数相对控制变量Ridge的组等权MAE改善约0.321dex，5折均为正；相对组成RF则约-0.0008dex。它有助于这个较简单的基线，但不能据此声称新增了独立物理信息。

结构字段核验发现：OBELiX r5y的主化学式为Li2CdCl4，True Composition为Li1.6Cd8Cl32，元素原子分数最大差约0.247。无法确认哪一字段正确，未修正原值。保留原502条试跑结果，另以最大原子分数差不超过0.005为结构字段一致性规则重跑501条晶胞面板；两个结构因子仍未获得稳定正增益。该敏感性是在发现数据问题后追加的，不是重新封存的确认性试验。

原试跑：`factor_mining_pilot.md`；结构一致性敏感性：`factor_mining_cell_formula_sensitivity.md`。逐条因子值、OOF预测、折成员和训练前配置见`experiments/factor_mining_v1/`及`factor_mining_v1_cell_formula_checked/`。图：`figures/factor_screen_incremental_value.png`。

下一轮优先检验具备清晰物理含义的结构/位点变量。先核验结构与样品对应，再冻结有限候选及反证标准；筛选在训练数据内进行，选定后用新的分组验证或真正独立来源确认。跨家族检验、多随机种子、来源平衡和多重比较处理尚未在本试跑完成。第一轮未找到稳定增益，不能据此否定体积或锂密度对传输的物理作用。

一条命令链可复现三部分：

```bash
python3 run_factor_mining.py
python3 run_factor_mining.py --check-cell-formulas
python3 -m src.summarize_factor_screen
```
'''
    (ROOT/'reports/factor_mining_summary.md').write_text(text)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':run()
