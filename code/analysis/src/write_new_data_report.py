"""Report newly linked data, their limits, and versioned correspondence decisions."""
import json
import pandas as pd
from common import ROOT,RAW,OUT

def main():
    s=json.loads((ROOT/'experiments/new_data_linkage_summary.json').read_text())
    base=OUT/'new_sources';d=pd.read_csv(base/'balzat2026_linked_experiments.csv')
    q=pd.read_csv(base/'balzat2026_698K_24h_repeats.csv');mapping=pd.read_csv(base/'resolved_mapping_review.csv')
    rank=s['protocol_ranking_sensitivity'];catalog=[
      {'resource':'Balzat et al. 2026 Li7SiPS8','reference':'10.1002/anie.5778118; data 10.17617/3.PA07LU','publication_year':2026,
       'data_type':'Experimental samples with synthesis and measurement conditions','retrieved':'32 sample rows; matched EIS headers for all 32; phase tables by same sample index',
       'new_to_project':'Yes: DOI and normalized nominal composition absent from pinned OBELiX',
       'license':'Article/SI CC-BY-4.0; Edmond archive CC-BY-SA-4.0','limitation':'4 synthesis-temperature conflicts, 1 time conflict; 30-row code demonstrator quarantined',
       'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC13383069/'},
      {'resource':'Balzat et al. 2025 Li4Si1-xSnxS4','reference':'10.1021/acs.chemmater.5c00358','publication_year':2025,
       'data_type':'Experimental structure and EIS figure links','retrieved':'33 structural sample rows, 11 compositions x 3; individual numeric conductivity not extracted',
       'new_to_project':'Yes: source DOI absent from OBELiX; do not count as 33 new conductivity labels',
       'license':'SI Figshare CC-BY-NC-4.0; article CC-BY-4.0','limitation':'No same-pellet identifiers; 3 phase-sum inconsistencies need visual review',
       'url':'https://pubs.acs.org/doi/10.1021/acs.chemmater.5c00358'},
      {'resource':'DigBat 2026 release','reference':'10.1016/j.nanoms.2026.07.001','publication_year':2026,
       'data_type':'Mixed experimental inorganic/polymer/gel and computational catalogue','retrieved':'Article metadata, official announcement and JS-only landing page; no tabular export',
       'new_to_project':'Potentially; overlap with existing literature not audited',
       'license':'Platform data license not yet verified','limitation':'Published 3816 experimental materials/27645 conductivity entries include multiple ions and electrolyte types; not all Li crystals',
       'url':'https://www.digbat.org/'},
      {'resource':'Materials Cloud first-principles Li screening','reference':'10.1039/D5EE07336G; 10.24435/materialscloud:xm-46','publication_year':2026,
       'data_type':'Computed structure and MD provenance; not experimental conductivity',
       'retrieved':f'{s["materialscloud_structure_nodes"]} structure nodes / {s["materialscloud_unique_compositions"]} normalized compositions; 153 kB structure package + README',
       'new_to_project':'Yes: structural data; zero experimental transport labels added','license':'CC-BY-4.0 per archive',
       'limitation':'17.6 GB total archive and trajectories not downloaded; input/relaxed nodes can share composition',
       'url':'https://archive.materialscloud.org/records/5zenj-34e64'},
      {'resource':'LatticeGraph conductivity atlas 2026','reference':'2026-09-30 atlas snapshot','publication_year':2026,
       'data_type':'Derivative aggregation of OBELiX and McHaffie','retrieved':'Source description inspected; not redownloaded as independent data',
       'new_to_project':'No new independent experimental source established','license':'Must preserve original dataset provenance',
       'limitation':'Merging existing datasets does not create new experimental validation',
       'url':'https://latticegraph.com/atlas/solid-electrolyte-ionic-conductivity'}]
    pd.DataFrame(catalog).to_csv(ROOT/'reports/new_data_catalog.csv',index=False)
    conflicts=d[d.synthesis_temperature_conflict|d.synthesis_time_conflict]
    conflict_table='\n'.join(f'| {r.sample_index} | {r.synthesis_T_K_table_S1:g} | {r.synthesis_T_K_phase_table:g} | {r.synthesis_time_h:g} | {r.synthesis_time_h_phase_table:g} |' for r in conflicts.itertuples())
    repeats='\n'.join(f'| {r.sample_index} | {r.sigma_mS_cm:.3f} | {r.relative_pellet_density_percent:.2f} | {r.tetragonal_wt_percent:g} | {r.amorphous_wt_percent:g} | {r.tetragonal_volume_A3:.1f} |' for r in q.itertuples())
    map_table='\n'.join(f'| {r.obelix_ID} / {r.obelix_formula} | {r.obelix_sigma_S_cm:.2g} | {r.caltech_sigma_S_cm:.3g} | ≈{r.preprint_digitized_sigma_S_cm:.2g} |' for r in mapping.itertuples())
    text=f'''# 第三轮：样品对应关系与新数据

2026-11-05。已取得一份真正新增到本项目的2026年实验表：**32次Li7SiPS8实验，只有1种名义配方**。同一来源的合成条件、25°C总电导率、相对密度、相组成及原始阻抗文件已通过样品index连接。另有2025年33份结构/EIS图对应卡和小型计算结构包。尚无新的传输定律。

## 2026年新增实验数据：从原文表连接到原始测量

来源：[Optimize Before You Synthesize](https://pmc.ncbi.nlm.nih.gov/articles/PMC13383069/)，2026年5月23日发表。公开数据：[Edmond 10.17617/3.PA07LU](https://doi.org/10.17617/3.PA07LU)。SI表S1给出32条温度、时间、电导率、压片密度；S2–S12给出按相同index标记的相组成和晶格；原始阻抗文本的表头也找到全部32个index。本文只复用已完成的实验，没有进行合成或新的DFT/MD。

已输出 `data/processed/new_sources/balzat2026_linked_experiments.csv`。每条记录保留表格页码、原PDF SHA256、两套合成条件、单位换算、对应原始阻抗文件及表头位置。电导率从mS/cm除以1000转换为S/cm。测量温度25°C，总电导率定义在SI S-4明确说明；不能把它称作bulk电导率。

原始仓库约299 MB、10186个ZIP成员。利用经Content-Range和ZIP CRC验证的分段读取，只取代码、README及5份阻抗文本。另从Europe PMC官方接口取得约60 MB的开放补充包，最终以其中的**正式SI表**作为实验值来源。

作者代码自称示例，只含30行且与正式表的编号/条件不完全一致，已经隔离在author_code_example_quarantined.csv；没有执行这份代码，也没有把示例数组当作32次实验。

## 首个可核查的同名义条件对照

以下4个样品在SI表S1和相组成表中均记为698 K、24 h；都是25°C总电导率。

| index | σ / mS cm⁻¹ | 相对压片密度 / % | 四方相 / wt% | 非晶 / wt% | 四方晶胞体积 / Å³ |
|---|---:|---:|---:|---:|---:|
{repeats}

最大/最小为{s['same_698K_24h_ratio']:.2f}倍。这是比跨论文同组成配对更明确的重复条件线索，但**名义温度与时间相同不代表所有样品状态相同**：密度、相含量和可能的粉体/接触/炉次条件仍有区别。

特别是31与32号，晶胞体积948.8与948.9 Å³、相对密度84.82%与83.81%，电导率却相差约14.6倍；非晶含量为3%与9%。这不能证明体积/密度不起作用，也不能由这一对建立“非晶越多越好”的规律。原作者已讨论未找到单一主导结构描述符，本项目不能把这一总体现象包装成新发现。

另一个实际影响是**“最好条件”的定义**：698 K、24 h的单次最大值为{rank['698K_24h_max']:.2f}，高于723 K、24 h的{rank['723K_24h_max']:.2f} mS/cm；但已有重复样品的均值分别为{rank['698K_24h_mean']:.3f}和{rank['723K_24h_mean']:.3f}，顺序相反。两组仅n=4和n=3，均值差的精确非参数bootstrap 95%区间为{rank['mean_difference_exact_bootstrap_95ci_mS_cm'][0]:.3f}至{rank['mean_difference_exact_bootstrap_95ci_mS_cm'][1]:.3f} mS/cm，不能确认优劣。这是“预测单次最佳值、典型性能还是可重复成功率”会影响材料/工艺排名的探索性实例，不是已验证的泛化失效定律。

本轮没有把EIS拟合误差当作样品间重复制备误差，也没有从4个样品估算普适噪声下限。

## 新数据也有条件冲突，不能直接合并训练

跨表核查得到：

| index | S1温度 / K | 相组成表温度 / K | S1时间 / h | 相组成表时间 / h |
|---|---:|---:|---:|---:|
{conflict_table}

7与10号的温度差均为273 K，提示可能有摄氏/开尔文标注问题，但这只是解释候选；22与23号还有数字次序差异，22号时间也不一致。两套值均保留，4条样品的合成元数据标记为待核查；没有选择更有利于模型的一套值。原始电导率仍保留。上述698 K、24 h的4个样品不在这些冲突记录中。

## 2025年另外33份结构—EIS对应卡

来源：[Li4Si1-xSnxS4研究](https://pubs.acs.org/doi/10.1021/acs.chemmater.5c00358)，2025年发表，源DOI不在当前OBELiX中。11种名义配方×3样品，已从SI的S9–S19表提取33条晶格和相含量，连接到S32–S42的对应样品阻抗图。

输出 `balzat2025_structure_EIS_links.csv`，包含结构表页码、EIS页码、原图路径和许可。**这不是33个已提取的电导率数值**：逐样品数值没有出现在可提取的SI文字中，因此对应列保持空值，没有把图中平均值复制给每个样品。相同样品标号也不等于已核实是同一颗压片。

还标记了{s['2025_phase_sum_flags_gt_0p1_percent']}条相分数加和偏离100%超过0.1个百分点的提取记录，供目视复核；不做自动归一化。来源许可按文件记录：正文CC-BY-4.0，Figshare的SI元数据标为CC-BY-NC-4.0。

## 旧硫硒标签：原图支持OBELiX的顺序

已从迁移后的[Cambridge官方ChemRxiv地址](https://www.cambridge.org/engage/chemrxiv/article-details/60c7513ebdbb892d55a3a06c)取得37页预印本v1。原图7c第一个分段的Se含量横轴从左向右为4→0，不能按递增坐标读取。

| OBELiX记录 / 名义组成 | OBELiX σ / S cm⁻¹ | Caltech对应 σ | 预印本图7c读图值 |
|---|---:|---:|---:|
{map_table}

数字化使用原始嵌入图，坐标锚点和像素位置保存在figure7_digitization_config.json及minafra2020_figure7_digitization.csv。读图误差暂按约±0.05 dex处理，仅为读取容差，不是实验置信区间。两条OBELiX值均落在该容差内，Caltech对应值相差约1.9 dex，提示其两条样品/标签对应可能反置。Caltech富Se行使用精修配方Li4SnS0.9Se3.1，需要与名义配方区分。

**这是公开预印本支持的对应判断，仍未直接核对最终版图7，故不改写任一源标签。**此外预印本正文已明确讨论与Kaib早期高值的差异并提出制备/测试参数解释，所以旧Li4SnSe4差异本身已有先前讨论。

## 2026数据库与计算数据检索

完整目录：`reports/new_data_catalog.csv`。

- DigBat的2026原论文报告3816种实验固态电解质及27645个电导率记录，但覆盖不同离子、无机/聚合物/凝胶，不能都计作锂晶体材料。本轮取得官方论文信息和平台首页；首页为动态Streamlit页面，尚未取得可审计的表格导出，也未确认平台数据许可，故没有把这些数量并入训练集。
- Materials Cloud取得{s['materialscloud_structure_nodes']}个结构节点、{s['materialscloud_unique_compositions']}种归一化组成。轻量结构包约153 kB，可读取晶胞和原子位置；全部轨迹约17.6 GB，未下载。它们是计算结构，不是新增实验电导率；输入/弛豫节点也不能重复计成材料。结构清单和JSON已输出。
- LatticeGraph新页面主要合并现有OBELiX与McHaffie，未认定为新的独立实验来源。
- Caltech官方API现已核实CC0-1.0许可，取代之前“许可未确认”的状态。新实验和补充文件保留各自许可，不能统一套用OBELiX许可。

## 当前最值得继续验证的问题

优先围绕2026年698 K、24 h重复样品做小范围审计：确认炉次、压片/粉体、原始拟合参数和非晶相组成能否解释差异，再检验按“典型性能/成功率”选择条件是否比单次最大值更稳定。当前32条数据来自一个研究和一种名义配方，选择性实验设计及样本数量限制都很强，尚不支持普适结论或机制发现。

离线重跑：`python3 run_new_data.py`。需要重新检索下载时使用`--download`。原始文件未改写，所有新增数据与原OBELiX分开保存，来源校验及跨表冲突均可追溯。
'''
    (ROOT/'reports/new_data_and_correspondence.md').write_text(text,encoding='utf-8')
    log=ROOT/'reports/research_log.md'
    if log.exists():
        original=log.read_text().split('\n## 第三轮新增数据')[0].rstrip()
        log.write_text(original+f'''\n\n## 第三轮新增数据与对应核查（2026-11-05）

按用户要求继续追查。取得2026年正式SI中的32次Li7SiPS8实验，逐条连接到相组成表和原始EIS表头；33份2025年结构/EIS图对应卡没有冒充数值标签。Materials Cloud小型包包含111个结构节点、52种归一化组成，没有新增实验传输标签。DigBat未取得可审计导出。

公开预印本图7的数字化更支持OBELiX两条硫硒标签的顺序，最终版图仍待直接核对，不改写源标签。2026年4个同名义698 K/24 h样品相差14.57倍，但条件、相组分和密度仍不足以识别机制；按最大值与按已有重复均值排序相反，n=4/3的bootstrap区间不能确认优劣。

已将30行作者示例数组隔离，正式32行数据来自SI表S1；跨表温度冲突4条、时间冲突1条均保留和标记。Caltech官方数据许可核实为CC0-1.0；新来源各自保留许可。离线复现命令python3 run_new_data.py。细节见new_data_and_correspondence.md；没有声明新物理规律。\n''',encoding='utf-8')
    print('Wrote new_data_and_correspondence.md and new_data_catalog.csv.')

if __name__=='__main__':main()
