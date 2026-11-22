"""Generate the second-stage report without editing the historical first-stage snapshot."""
import csv,json
import pandas as pd
from common import ROOT,OUT,RAW

def main():
    r=ROOT/'reports';s=json.loads((ROOT/'experiments/focused_review_summary.json').read_text())
    first=json.loads((ROOT/'experiments/first_test.json').read_text())['results']
    v=first['cross_doi_lattice_1pct_strict'];c=s['common_conductivity_support_sensitivity']
    cases=pd.read_csv(OUT/'focused_case_decisions.csv');annotations=pd.read_csv(OUT/'primary_source_annotations.csv')
    manifest=json.loads((RAW/'primary_sources/manifest.json').read_text());pdf=json.loads((ROOT/'experiments/pdf_extraction.json').read_text())
    # Bibliographic metadata downloaded directly from Crossref; no reconstructed authors.
    bibliography=[]
    for key in ['kaib2013','minafra2021','nasicon2014','aono1990','hf1986','hf1993','garnet2017','garnet2010']:
        m=json.loads((RAW/'primary_sources'/f'{key}_crossref.json').read_text())['message']
        authors='; '.join(' '.join([a.get('given',''),a.get('family','')]).strip() for a in m.get('author',[]))
        bibliography.append({'key':key,'Title':' '.join(m.get('title',[])),'Authors':authors,
            'Year':m.get('published',{}).get('date-parts',[['unknown']])[0][0],
            'Journal':'; '.join(m.get('container-title',[])),'DOI':m['DOI'],
            'Access':'Published SI and original CIFs' if key in ['kaib2013','minafra2021'] else 'Published SI and abstract' if key=='garnet2017' else 'Publisher abstract' if key in ['garnet2010','hf1993','nasicon2014'] else 'Bibliographic metadata only',
            'Limitations':'Exact sample-level evidence is recorded separately; metadata/abstract is not full-text validation.'})
    pd.DataFrame(bibliography).to_csv(r/'primary_literature_review.csv',index=False)
    table='\n'.join(f'| {row.formula} | {row.ratio:.1f}倍 | {"保留，但条件未统一" if row.survives_v2_quality else "排除；组成待修正"} |' for row in cases.itertuples())
    text=f'''# 第二轮：原文条件核查与反证检验

日期：2026-11-05，Asia/Shanghai。继续首轮任务，重点回溯原先5个大差异组，并检验跨库差异的来源。**尚未发现新的离子传输规律，也未证明同一完整原子结构在相同条件下对应不同电导率。**

## 更正与可追溯性

首轮备注筛选只识别7条警告，漏掉了“composition should be corrected”、结构待匹配与重复等信息。v2对全表统一应用与电导率无关的规则，标记59条待核查记录。已修正的备注如“partial occupancy corrected”不自动排除。28组/45对保留严格配对，典型差异为{v['median_group_median_abs_delta_dex']:.3f} dex，约{10**v['median_group_median_abs_delta_dex']:.2f}倍，组bootstrap 95%区间{v['group_bootstrap_95ci'][0]:.3f}–{v['group_bootstrap_95ci'][1]:.3f} dex。3/28组仍超过10倍。这取代首轮的38组、2.3倍、5个大差异组。

原始数据未改写；首轮结果快照在experiments/stage1_snapshot/。外部公式中的制表符已显式清理，合法配方恢复匹配，共有组成+来源组由215增为216，大差异组由18增为19；剩余4条不支持的复合/晶相/畸形配方逐条保留排除原因。

同时修正两项分析细节：显式bulk子集现在使用IC(Bulk)值，而不是主要标签；最大组敏感性现在实际删除严格集合中差异最大的组。删后{first['remove_largest_strict_group']['remaining_groups']}组的典型差异为{first['remove_largest_strict_group']['median_group_delta']:.3f} dex。所有统计仍为探索性，规则变更不是预注册确认性检验。

## 原先5个案例逐条结论

| 组成 | 原始数据库标签比值 | 本轮判断 |
|---|---:|---|
{table}

逐条ID、标签、来源链接、原始备注、温度证据、测量定义、制备/杂相和未决事项见[data/processed/primary_source_annotations.csv](../data/processed/primary_source_annotations.csv)。没有用摘要中另一种组成的温度或性能替代目标记录的信息。

### Li4SnSe4：粗晶格相同不等于完整结构相同

2013年[原始论文摘要](https://pubs.acs.org/doi/10.1021/cm400541n)明确给出20°C时2×10⁻⁵ S/cm，与OBELiX对应标签一致。2021年对应标签为4.5×10⁻⁸ S/cm，Caltech为4.79×10⁻⁸ S/cm；两库对此晚期低值相近，但并非独立实验。

已下载两项研究通过出版社公开发布的原始CIF，未使用随机扰动版作此比较。晶格长度最大相对差约{s['Li4SnSe4_original_CIF_comparison']['max_relative_length_difference']*100:.3f}%。2013年模型的3条Li行占位均为1，2021年为1、1、0.5。因此这不是两份相同锂位点模型。不同衍射方法和精修参数也会改变模型，不能据此断言样品实际无序变化就是电导率差异的原因。

2021年[公开补充材料](https://doi.org/10.1021/acs.chemmater.0c04150.s001)Table S2还报告Li4SnSe4样品含2.5 wt% Li2Se、2.3 wt% SnSe2。相纯度、压片、真实锂缺陷和测量分量仍未控制。原文摘要已讨论非单调的结构—传输关系，不能把“有最优几何/无序”作为本项目新发现。

### 两个Ti-NASICON组：暂不具备严格比较资格

yp3和pwy在源表已有组成待修正备注，原先误纳入严格集合。2014年[论文摘要](https://www.sciencedirect.com/science/article/abs/pii/S0167273814003336)区分bulk和晶界电导率；目前未取得可靠可读全文来验证每条数据属于哪个分量或具体温度。原表标签保持原样，这两组暂时不用于结构决定性论证。

### Hf-NASICON与Li5La3Ta2O12：条件仍未统一

1986/1993年的In-Hf配对缺完整原文条件，不能识别差异来源。1993年摘要的298 K最高值属于另一种Fe掺杂组成，不能赋给目标In行。

2010年[溶胶凝胶论文摘要](https://www.sciencedirect.com/science/article/pii/S0167273809004068)明确Li5La3Ta2O12在室温的**总电导率**为1.54×10⁻⁶ S/cm，并说明1173 K烧结5 h。2017年公开SI可读，但尚未核实x=0记录对应的是相同测量分量及样品条件。两者仍是未解释的记录差异，不能视为机制证据。

## 跨库差异：强表面关联，但反证暴露低电导率混杂

按相同归一化组成+文献DOI聚合后，共{s['n_shared_groups']}组，其中{s['n_large_discrepancy']}组相差>1 dex。Caltech的最低测量温度标记分布为：

| 标记 | 相差>1 dex | 比例 |
|---|---:|---:|
| 有数值且>308.15 K | {s['highT_large_n']}/{s['highT_marker_n']} | {s['highT_large_n']/s['highT_marker_n']:.1%} |
| 无数值高温标记 | {s['no_marker_large_n']}/{s['no_marker_n']} | {s['no_marker_large_n']/s['no_marker_n']:.1%} |

全表差异率之差约{(s['highT_large_n']/s['highT_marker_n']-s['no_marker_large_n']/s['no_marker_n']):.3f}，论文DOI聚类bootstrap 95%区间{s['doi_cluster_bootstrap_rate_difference_95ci'][0]:.3f}–{s['doi_cluster_bootstrap_rate_difference_95ci'][1]:.3f}。常规Fisher检验p={s['exploratory_fisher_p']:.3g}，但它假定各组独立，且本问题是在看过差异后提出，不能作为确认性显著性证据。同一论文来源仍不保证同一样品。

关键反证：有标记组的Caltech电导率中位数log10σ={s['marker_conductivity_distribution']['True']['median_log10_sigma']:.2f}，而无标记组为{s['marker_conductivity_distribution']['False']['median_log10_sigma']:.2f}，两组落在明显不同的数值范围。限制到两组共同覆盖区间log10σ=[{c['caltech_log10_interval'][0]:.3f}, {c['caltech_log10_interval'][1]:.3f}]后：有标记为3/21，无标记为1/30；常规Fisher p={c['descriptive_fisher_p']:.3f}，论文聚类bootstrap差异率区间{c['doi_cluster_bootstrap_rate_difference_95ci'][0]:.3f}–{c['doi_cluster_bootstrap_rate_difference_95ci'][1]:.3f}。

**共同范围分析后，没有足够证据确认温度标记具有独立作用。**该范围的样本少，也不能反过来证明完全没有作用。未知标记不等于直接室温测量；最低测量温度也不是OBELiX标签的已证实温度。推断：电导率分布差异是重要混杂，当前无法量化它解释了多少关联，也不能直接宣称哪份数据库外推错误。

出处：data/processed/cross_dataset_temperature_audit.csv、cross_dataset_common_support.csv及experiments/focused_review_summary.json。图：figures/source_discrepancy_audit.png。种子20261105，5000次按DOI聚类bootstrap；阈值与共同区间分析为事后敏感性检查。

## 新的待核查候选，未改写标签

2021年来源中，OBELiX的ar1（Li4SnS3Se）为7.5×10⁻⁵ S/cm、cz2（Li4SnSSe3）为9.5×10⁻⁷ S/cm；Caltech同文献中接近的高/低值分别对应更富Se/更富S组成。两条记录可能存在标签或样品对应互换。公开SI能确认对应晶格/精修组成，但没有直接核实原始电导率图的逐点对应。因此仅提出配对核查候选，**没有自动交换或纠正这两条标签**。见candidate_label_assignment_review.csv。

## 可复现性、访问限制与下一步

已归档{len(manifest['files'])}份公开文件/元数据，当前记录{len(manifest['failures'])}次访问失败（含先前重复尝试）；原始文件路径、URL、SHA256、许可证信息均在data/raw/primary_sources/manifest.json。下载到3篇研究的公开补充PDF与原始CIF，文本提取详情在experiments/pdf_extraction.json；PDF可提取文字不等于图表已逐点验证。完整正文及部分机构库返回403或不可访问，未绕过付费墙。

本轮仍是前期审计和可证伪线索，不提升至重要科学发现。最值得继续获取的是：2021年原始电导率图/数据及测量方法；2014年NASICON样品组成和bulk/晶界定义；在电导率共同覆盖范围内的新来源配对。拿到这些才能区分真实样品状态效应和数据库标签问题。当前证据更支持优先建立“样品—结构—测量”对应关系，而不是宣布静态结构无效。
'''
    (r/'focused_source_review.md').write_text(text,encoding='utf-8')
    # Keep hypotheses fixed; append outcomes rather than silently changing thresholds.
    status=[
      {'hypothesis':'H02','status':'Not confirmed','evidence':'Quality v2 leaves 28 groups, typical difference 0.316 dex; CI includes <0.3; matched experimental conditions unavailable.'},
      {'hypothesis':'H04','status':'Descriptive criterion met, correctness unresolved','evidence':'19 shared composition/source aggregates differ >1 dex; not necessarily same samples.'},
      {'hypothesis':'H12','status':'Non-Arrhenius explanation untested','evidence':'Temperature-marker association weakens on common conductivity support; no multi-temperature curves fitted.'}]
    pd.DataFrame(status).to_csv(OUT/'hypothesis_status_updates.csv',index=False)
    print('Wrote focused_source_review.md, primary_literature_review.csv and explicit hypothesis outcomes.')

if __name__=='__main__':main()
