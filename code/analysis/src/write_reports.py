"""Build auditable first-stage reports from experiment artifacts and curated citations."""
import csv,json
from datetime import datetime
import pandas as pd
from common import ROOT,OUT,RAW,SHA

R=ROOT/'reports'

# Findings below are short paraphrases of accessible primary-source text; no quotations.
LITERATURE=[
['OBELiX: a curated dataset of crystal structures and experimentally measured ionic conductivities for lithium solid-state electrolytes',
 'Félix Therrien; Jamal Abou Haibeh; Divya Sharma; Rhiannon Hendley; Leah Wairimu Mungai; Sun Sun; Alain Tchagang; Jiang Su; Samuel Huberman; Yoshua Bengio; Hongyu Guo; Alex Hernández-García; Homin Shin',2026,'Digital Discovery','10.1039/D5DD00441A',
 'Can an experimental structure-conductivity benchmark support reliable ML?', 'Literature curation and seven ML baselines',
 'Curated 599 measurements and 321 CIFs; simple models outperform tested geometric models.',
 'Preprint v2 sections 3–5, Fig.3 and benchmark discussion; repository downloaded',
 'Small heterogeneous dataset; missing sample conditions; perturbed public CIF coordinates',
 'Conditional repeatability and model evaluation under normalized composition identity',
 'https://arxiv.org/html/2502.14234v2','Full preprint v2 read; journal metadata checked; publisher full text returned 403'],
['Classification of (dis)ordered structures as superionic lithium conductors with an experimental structure–conductivity database',
 'Daniel B. McHaffie; Zachery W. B. Iton; Jadon M. Bienz; Forrest A. L. Laskowski; Kimberly A. See',2025,'Digital Discovery','10.1039/D5DD00052A',
 'Can disordered structures be encoded for superionic classification?', 'Transfer-learned graph features and AtomSets classification',
 'Uses disorder-compatible features; reports experimental confirmation for Li9B19S33.',
 'Publisher abstract; indexed Table 1: 571 measurements / 548 structures; public 571-row CSV downloaded',
 'ICSD identifiers do not grant access to original CIFs; classification does not establish regression accuracy',
 'Cross-dataset label definitions, extrapolation and shared-source contamination',
 'https://pubs.rsc.org/en/content/articlelanding/2025/dd/d5dd00052a','Abstract and indexed Table 1 inspected; full HTML/PDF direct access blocked'],
['A database of experimentally measured lithium solid electrolyte conductivities evaluated with machine learning',
 'Cameron J. Hargreaves; Michael W. Gaultois; Luke M. Daniels; Emma J. Watts; Vitaliy A. Kurlin; et al. (full list at source)',2023,'npj Computational Materials','10.1038/s41524-022-00951-z',
 'How reliable are experimental conductivity datasets and chemical extrapolation?', 'Expert curation; composition models; leave-one-cluster-out evaluation',
 'Reports 820 temperature-dependent entries and 465 room-temperature values; examines chemical extrapolation.',
 'Publisher text: database construction and supervised learning sections',
 'Mixed bulk/total measurements and publication selection; duplicate aggregation changes target',
 'Conditions needed to separate sample-dependent variability from predictor error',
 'https://www.nature.com/articles/s41524-022-00951-z','Accessible publisher indexed full-text sections read'],
['Effect of Cation Disorder on Lithium Transport in Halide Superionic Conductors',
 'Peichen Zhong; Sunny Gupta; Bowen Deng; KyuJung Jun; Gerbrand Ceder',2024,'ACS Energy Letters','10.1021/acsenergylett.4c00799',
 'How does Zr disorder enable Li transport in Li2ZrCl6?', 'Thermodynamic and kinetic computational modeling',
 'Zr disorder promotes Li/vacancy disorder and helps explain processing-dependent conductivity.',
 'Author-hosted published PDF, abstract and results', 'Material-specific; equilibrium disorder and synthesis accessibility differ',
 'Can cheap occupancy descriptors distinguish accessible nonequilibrium states?',
 'https://ceder.berkeley.edu/publications/2024_Peichen_CationDisorder.pdf','Published PDF accessible and read'],
['Disorder-induced enhancement of lithium-ion transport in solid-state electrolytes',
 'Zhimin Chen; Tao Du; N. M. Anoop Krishnan; Yuanzheng Yue; Morten M. Smedskjaer',2025,'Nature Communications','10.1038/s41467-025-56322-x',
 'How does disorder alter Li3PS4 transport?', 'Deep-learning-potential dynamics and local softness analysis',
 'Connects disorder, heterogeneous hopping and low-temperature non-Arrhenius behavior in Li3PS4.',
 'Publisher abstract and indexed results', 'Specific chemistry; simulations do not establish a universal static descriptor',
 'Whether static occupancy captures the relevant dynamical heterogeneity across families',
 'https://www.nature.com/articles/s41467-025-56322-x','Publisher indexed abstract/results read; direct page later redirected'],
['Disorder-Mediated Ionic Conductivity in Irreducible Solid Electrolytes',
 'Victor Landgraf; Mengfu Tu; Wenxuan Zhao; Anastasia K. Lavrinenko; Zhu Cheng; Jef Canals; Joris de Leeuw; Swapna Ganapathy; Alexandros Vasileiadis; Marnix Wagemaker; Theodosios Famprikis',2025,'Journal of the American Chemical Society','10.1021/jacs.5c02784',
 'How does local energetic disorder influence conducting-network connectivity?', 'Experimental characterization and local-environment-dependent percolation analysis',
 'Uses percolation with environment-specific activation energies to interpret disordered electrolyte transport.',
 'Open PMC article and publisher data-availability statement', 'Model and material assumptions must be retained when transferring descriptors',
 'Can existing released transport networks test geometry-only explanations cheaply?',
 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12147116/','Open full text inspected; trajectory data not downloaded'],
['Triggering dynamically disordered lithium sublattice in superionic conductors',
 'Chaohong Guan; Jiawei Zong; Jiacong Li; Runxin Ouyang; Yifeng Zhao; Fuqiang Huang; Hong Zhu',2026,'Nature Communications','10.1038/s41467-026-71304-3',
 'Can polyanion motion induce a dynamically disordered conducting Li sublattice?', 'Atomistic simulations and experimental material comparison',
 'Links polyanion rotation to Li disorder; reports an experimentally improved electrolyte.',
 'Publisher indexed results/discussion; published March 31, 2026',
 'Dynamic descriptors require trajectories; high-temperature correlations need room-temperature validation',
 'Which dynamic effects cannot be inferred from mean static CIFs?',
 'https://www.nature.com/articles/s41467-026-71304-3','Indexed publisher full-text results read'],
['Data-driven Prediction of Ionic Conductivity in Solid-State Electrolytes with Machine Learning and Large Language Models',
 'Haewon Kim; Taekgi Lee; Seongeun Hong; Kyeong-Ho Kim; Yongchul G. Chung',2026,'The Journal of Chemical Physics (linked publication; details not audited)','10.1063/5.0307954',
 'Can geometric descriptors or CIF metadata support conductivity prediction?', 'Gradient-boosted regression and fine-tuned language models',
 'Abstract reports 499 records and correlations with probe-occupiable volume and cell parameters.',
 'Author preprint v2 abstract; linked journal DOI', 'Split and overlap details require full-text verification before comparing MAEs',
 'Whether geometric signals survive source- and chemistry-held-out evaluation',
 'https://arxiv.org/abs/2601.10997','Abstract only; HTML attempt failed; reported MAEs not treated as comparable'],
['Design principles for solid-state lithium superionic conductors',
 'Yan Wang; William D. Richards; Shyue Ping Ong; et al. (full list at source)',2015,'Nature Materials','10.1038/nmat4369',
 'What structural features facilitate fast lithium transport?', 'First-principles structural and migration analysis',
 'Established structural design principles predate this project.',
 'Publisher bibliographic record; author-hosted paper located', 'Not reanalyzed in this first pass',
 'Any proposed universal geometry rule must be checked against this prior art',
 'https://www.nature.com/articles/nmat4369','Bibliographic and contextual scope check only; no quantitative claim extracted'],
['Diffusion mechanisms of fast lithium-ion conductors',
 'KyuJung Jun; Yu Chen; Grace Wei; Xiaochen Yang; Gerbrand Ceder',2024,'Nature Reviews Materials','10.1038/s41578-024-00715-9',
 'How do structure and chemistry combine to control transport?', 'Review (context only; not independent experimental evidence)',
 'Organizes known structural, chemical and dynamical mechanisms.',
 'Publisher abstract and figure descriptions', 'Secondary synthesis; primary studies required for mechanism claims',
 'Separate established mechanism classes from genuinely new conditional relationships',
 'https://www.nature.com/articles/s41578-024-00715-9','Abstract and outline only; used for literature navigation']]

# Scores are feasibility judgments, not evidence of scientific novelty or acceptance odds.
# id, hypothesis, rationale/prior, significance, support/refute data, confounders, strongest counterexample, 6 scores
HYPOTHESES=[
('H01','归一化化学式后，官方划分仍存在至少一种跨集合相同组成。','化学式倍数写法可能不同；OBELiX已防泄漏，但本版本归一化细节待审计。','改进组成泛化评估；不能据此指控结构泄漏。','固定版本CSV、官方ID；归一化后集合交集应为空才能反驳。','不同晶相、标签来源、近似归一化容差。','相同组成位于不同空间群，且清除后性能没有实质变化。',(3,3,5,5,5,4)),
('H02','同组成同空间群且晶格相差≤1%的跨论文材料组，严格质量筛选后典型差异仍≥0.3 dex。','OBELiX Fig.3已有重复测量差异；新价值须来自条件分解而非再次展示差异。','为样品条件补充和可识别性分析确定目标。','逐条配对；统一温度和bulk/total后重新检验；阈值为探索性设定。','晶相细节、孔隙率、温度、制备、测量定义、CIF错配。','统一全部可观测实验条件后差异接近测量误差。',(2,4,5,4,5,3)),
('H03','重复组内中位数重代入偏差与留一重复预测误差相差≥0.2 dex，不能互换为普适预测下限。','样本统计量含被评估标签；有限样本乐观偏差是已知统计现象。','明确预测对象：新样品测量、材料中位数、bulk或total。','各组MAD/LOO、独立重复实验、合成负对照。','组大小、标签异质性、重复组选择偏差。','独立大量重复与模型条件分布给出稳定一致的条件误差界。',(2,4,5,5,5,3)),
('H04','匹配同组成与同论文后，两数据集仍有至少5组标签差异>1 dex。','不同提取、外推或测量定义可造成差异；已有数据库异质性研究。','定位最值得回溯的标签。','OBELiX与Caltech CSV；原文核查每个大差异组。','多相、多个同文样品、匹配聚合错误。','逐条样品对应后差异全部消失。',(3,3,5,5,5,4)),
('H05','按来源与组成连通分组评估，RF误差比随机拆分高≥0.3 dex。','来源相似性已被OBELiX和Hargreaves明确讨论；复现性对照。','约束实际可用的跨材料外推能力。','固定RF、3种子、随机和连通分组；后续配平目标分布。','测试难度、训练规模和分布变化。','匹配测试分布和样本量后差异消失。',(1,3,5,5,5,4)),
('H06','cell特征在来源外推时的增益小于随机拆分时的增益。','晶格参数可能兼具物理信号和来源代理；Kim等已研究几何特征。','区分物理泛化与样本内插值。','组成/组成+cell消融，固定分组和种子。','组成覆盖、空间群数值编码、模型容量。','多个独立数据集中几何增益同样稳定。',(3,4,5,5,5,4)),
('H07','硫化物家族完全留出后，RF不能优于训练集中位数基线。','组成域外外推困难并非新结论；需确定失效范围。','防止把随机测试性能误读为新家族筛选能力。','来源清除的leave-chemistry-out预测。','化学类别不等于结构家族，标签分布不同。','多模型与新硫化物数据一致优于基线。',(2,3,5,5,5,4)),
('H08','部分占位与电导率的正相关在控制结构家族后显著减弱。','Zhong、Chen、Landgraf、Guan已表明无序类型和局部网络重要。','检验单一无序标量是否掩盖不同机制。','原始未扰动CIF优先；家族内占位与缺陷分析。','CIF可用性选择、占位归一化、混合位点与空位混淆。','每个家族内仍有一致、独立可复现的单调关系。',(3,4,4,3,5,3)),
('H09','近似匹配CIF的几何描述符在来源留出预测中引入更大残差。','OBELiX公开记录close match；方向尚不确定。','确定可接受的结构匹配精度。','close match分层、组成配平、成对替换CIF。','高难材料更容易缺CIF；家族分布不均。','同样本精确/近似CIF替换没有可复现差异。',(3,4,4,3,5,3)),
('H10','把左删失标签赋值为1e-15比赋值为检测上界显著改变低导体误差与排序。','OBELiX预印本注明图中极低值；不能把画图约定等同真实测量。','厘清删失处理对结论的敏感性。','区间/删失回归，与精确标签排除策略比较。','检测阈值与家族相联；不同指标权重。','使用删失似然后结论与所有合理处理方式一致。',(2,3,5,5,5,4)),
('H11','用已发表迁移网络的瓶颈能量分位数比平均几何空隙更稳定地解释跨家族活化能。','Landgraf已有局部能量渗流，Wang已有结构原则；新颖性需独立检验。','可能形成物理可解释的可迁移描述符。','公开轨迹/能垒表，不新增DFT；预留外部家族。','电荷、载流子浓度、相关跳跃、温度。','简单活化能基线更好，或只能在原家族成立。',(3,5,4,2,4,3)),
('H12','非Arrhenius曲率指标解释高温外推与直接室温测量的系统性偏差。','Chen已有非Arrhenius现象；不能只用单个室温点检验。','校正跨温度比较和实验数据融合。','至少3–5温度点、外推标记、原始Arrhenius曲线；Mac可拟合。','相变、测量定义、温度区间、数字化误差。','在相同相与测量条件下曲率不解释外推误差。',(3,5,4,2,5,3))]

def write(name,text): (R/name).write_text(text.strip()+'\n',encoding='utf-8')
def main():
    R.mkdir(exist_ok=True)
    fields=['Title','Authors','Year','Journal','DOI','Scientific question','Method','Main finding','Supporting evidence','Limitations','Possible unresolved problems','Source URL','Access status']
    with (R/'literature_review.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(LITERATURE)
    audit=json.loads((ROOT/'experiments/audit_summary.json').read_text())
    first=json.loads((ROOT/'experiments/first_test.json').read_text())['results']
    valid=json.loads((ROOT/'experiments/validation_summary.json').read_text())
    metrics=pd.read_csv(ROOT/'experiments/baseline_metrics.csv')
    purge=pd.read_csv(ROOT/'experiments/official_purge_negative_control.csv')
    strict=first['cross_doi_lattice_1pct_strict']; disp=first['dispersion_estimators']
    def metric(split,mode='composition_cell',model='RF'):
        s=metrics[(metrics.split==split)&(metrics.features==mode)&(metrics.model==model)].mae_dex
        return f'{s.mean():.3f} ± {s.std():.3f}'
    write('literature_review.md', '''# 首轮文献与创新性审查（2026-11-05）

本轮是目标明确的文献筛查，不是已完成的系统综述。检索了指定DOI、实验电导率数据库、结构无序、迁移网络、非Arrhenius和2026年工作。逐篇访问状态、科学问题和限制见 literature_review.csv（10项）。只读到摘要的论文没有推测其验证细节，也不直接比较其MAE。

已有研究已讨论重复实验离散、样品条件缺失、按来源/组成划分、无序兼容模型、局部能量渗流及动态无序。重新观察这些现象不构成原创发现。OBELiX期刊论文发表于2026年，不能只按2025年预印本引用。其预印本v2可访问；RSC全文直连403，部分期刊内容只能通过索引读取。

最有价值的未决方向是**在清楚定义预测对象后，实验条件、结构表示与来源选择各自留下多少可识别的信息缺口**。这是本项目的研究判断，不是文献已证明或本轮已发现的物理机制。重复组重代入离差不能自动成为任何未来测试集的普适误差下限；这一统计问题也不能包装成新的传输物理。

Materials Project首页访问403，本轮未调用API、未索取密钥、未获取其结构；ICSD只使用已公开ID和许可发布的CIF。Caltech公共记录和CSV可访问；第三轮通过官方API核实数据许可为CC0-1.0，此信息取代前两轮“许可未确认”状态；证据在data/raw/new_sources/caltech_record_metadata.json。

近期线索另含DigBat（2026年数据库平台，10.1016/j.nanoms.2026.07.001）以及一份2027年才开放的Zenodo数据（10.5281/zenodo.18506070）。前者尚未完成论文/许可核查，后者目前封存，均未作为验证证据。下一轮检索仍需前向引文追踪与逐条原文复核，不能声称已排除所有先前研究。
''')
    write('data_audit.md',f'''# 数据审计

固定OBELiX提交：`{SHA}`。SHA256和来源在 data/raw/download_manifest.json；原始文件未改写。此版本未必与论文所用v1.0.0相同。

| 项目 | 实测数量 |
|---|---:|
| 记录 / 唯一ID | {audit['n_records']} / {audit['unique_ids']} |
| 精确标签 | {audit['exact_labels']} |
| 左删失标签 | {audit['left_censored']} |
| 有CIF | {audit['has_cif']} |
| CIF至少一行占位不等于1 | {audit['partial_cif']} |
| 标记close match | {audit['close_match']} |
| 原始Family缺失 | {audit['missing_original_family']} |
| 来源DOI缺失 | {audit['missing_doi']} |
| 原始note含质量警告 | {audit['curation_warning']} |

37条删失记录：36条 `<1E-10`，1条 `<1E-8`，保留上界；log10_sigma为空，仅排除出需要精确标签的分析。599条均保留，没有物理删除或把删失标签赋成1e-15。逐条转换/排除见 cleaning_log.csv；原始列缺失计数见 experiments/audit_summary.json。单位依据数据字典为S/cm，尚未逐篇确认原文单位换算。

归一化组成+空间群识别到{audit['repeated_comp_sg_groups']}个重复组、{disp['n_records']}条精确记录；只比较原始化学式字符串得到44组/111条。论文报告48组/122条，分组定义和版本不同，不能说本轮精确复现论文统计。归一化按元素原子分数保留10位，不合并近似掺杂比例。方括号与嵌套括号、水合加合物语法均有明确处理和测试。

CIF审计使用针对本批pymatgen输出的受限loop读取器，未安装pymatgen、未展开对称等价位点。249/321只是“至少一条物种行占位偏离1”的操作定义，不能当作无序强度或局部短程有序；与论文245/321不同，尚未定位全部差异。没有发现物种行占位<0或>1；这不等于验证了所有重叠位点总占位及CIF组成正确。

公开CIF有坐标扰动，且部分是近似匹配结构。几何瓶颈、SOAP和原子连通性尚未计算；不能将本轮粗结构匹配当成原子结构相同。质量规则v2标记{audit['curation_warning']}条待核查备注，覆盖组成修正、结构匹配、重复记录及标签问题；所有记录保留。首轮v1只标记7条，漏掉“composition should be corrected”等备注，已更正。规则独立于电导率、应用全表；明确已修正的备注不自动排除。版本与正则见experiments/quality_rules.json，首轮结果快照在experiments/stage1_snapshot/。

化学分类为可复现的互斥启发式：O+S单列；其后有O归oxide/oxyanion，有S归sulfide/thioanion，再判卤化物、氮化物、含H及其他。因此含卤硫化物仍在硫化物类，氧卤化物在氧化物类；硒化物归other。此分类不是原始结构Family。后者仅修正大小写和4个明确别名，原始列保留。原始结构家族、组成、空间群、来源应联合用于后续分组。

官方split在归一化组成后有{valid['normalized_compositions_cross_official_split']}种交集，涉及{valid['records_involved']}条记录：Li3.4Ge0.4P0.6S4与其三倍式，Li3.35Ge0.35P0.65S4与其三倍式，空间群分别11与137。见 official_composition_overlap.csv。它证明有相同组成跨集合，不证明相同晶相/结构跨集合。严格基准以全部599条记录先构造组成/DOI传递连通分量，再筛精确标签，避免删失记录充当隐藏桥梁。

没有逐条温度、压片/烧结、孔隙率、相纯度和完整阻抗定义，不能检验条件是否一致，也不能拟合可识别的条件效应。IC(Total)/IC(Bulk)仅部分可用；两者同时存在时主要标签优先total，不能混称bulk。
''')
    lines=['# 探索性假设排名','', '评分1–5；顺序为新颖性、科学影响、可证伪性、数据可用性、计算可行性、独立验证潜力。评分是判断，非发现证据。初始数据审计后产生假设；未预注册，不能把探索性阈值当成确认性检验。', '', '| ID | 六项评分 | 总分 | 假设 |','|---|---|---:|---|']
    for id,h,why,impact,data,confound,counter,scores in sorted(HYPOTHESES,key=lambda h:sum(h[-1]),reverse=True):
        lines.append(f'| {id} | {", ".join(map(str,scores))} | {sum(scores)} | {h} |')
    lines+=['','优先三项为H01、H02、H03：先解决材料身份和预测对象，再解释结构信号。H05高可行但新颖性低，仅作对照。H01已做原始记录核查与清除训练连通分量的敏感性检验；H02已做严格配对与bootstrap；H03已做重代入/留一比较。都尚无独立实验验证。']
    for id,h,why,impact,data,confound,counter,scores in HYPOTHESES:
        lines += ['',f'## {id}：{h}',f'理由与先前研究：{why}',f'意义：{impact}',f'支持或反驳的数据：{data}', '计算：均可在MacBook上完成统计检验；H08/H09需要进一步结构验证，H11/H12需要获取现有数据，不新增DFT/MD。', f'混杂：{confound}',f'最强反证：{counter}']
    write('hypothesis_ranking.md','\n\n'.join(lines))
    write('discovery_report.md',f'''# Task 1–5 结果（已应用第二轮质量规则修正）

结论：目前没有新传输定律或重大科学发现。已完成可复现的数据审计、文献初筛、12个可证伪假设和首轮低成本检验。首轮结果属于描述性证据及探索性样本外评估，不支持因果机制、新材料或期刊录用主张。

## 重复材料检验

归一化组成与空间群相同的51组中，12组的组内配对差异中位数超过1 dex。进一步限定跨论文、六项晶格参数最大相对差≤1%，并排除close match与note警告后，有{strict['n_pairs']}对、{strict['n_groups']}组。每组先取绝对log差中位数，再对组取中位数，结果为{strict['median_group_median_abs_delta_dex']:.3f} dex，即约{10**strict['median_group_median_abs_delta_dex']:.2f}倍；组成组bootstrap 95%区间为{strict['group_bootstrap_95ci'][0]:.3f}–{strict['group_bootstrap_95ci'][1]:.3f} dex。该区间不是对物理机制或全部材料总体的置信保证。

严格集合中{round(strict['fraction_groups_median_delta_gt_1dex']*strict['n_groups'])}/{strict['n_groups']}组的配对差异中位数超过10倍。去除当前严格集合内差异最大的组后，剩余{first['remove_largest_strict_group']['remaining_groups']}组，典型差异为{first['remove_largest_strict_group']['median_group_delta']:.3f} dex。仅凭同ICSD号且跨论文只剩1对；统一显式total定义也只有1对，没有足够样本做可靠条件比较。不同组成组可能共享论文，当前组bootstrap可能低估来源相关带来的不确定性。首轮5/38的结果因备注筛选遗漏而被本版替代，原始结果快照保留。

H02探索性点估计超过0.3 dex，但区间下界低于0.3，故不能确认该阈值；更不能证明相同真实原子结构必然对应不同电导率。最强替代解释包括测量对象混用、温度、样品微结构、相纯度和结构匹配问题。

## 误差下限与预测对象

129条重复组记录的组内中位数重代入平均绝对偏差为{disp['record_weighted_resub_mad']:.3f} dex；预测被留出的同组记录时变为{disp['record_weighted_loo_mad']:.3f} dex。两者目标不同，后者还包含有限重复数的估计误差；任何一个数都不是已证明的结构模型Bayes误差下限。H03样本描述支持两个估计量不可互换，但这是统计澄清，非新物理。

## 模型与反证

固定128棵树、叶节点至少3条、单线程、种子17/42/2026，不调参。误差单位为log10(S/cm)，±为三种子样本标准差，不是95%置信区间。

| 评估 | RF：组成+cell | 中位数基线 |
|---|---:|---:|
| 随机划分（诊断） | {metric('random_diagnostic')} | {metric('random_diagnostic',model='median')} |
| 组成+论文连通分组 | {metric('composition_doi_components')} | {metric('composition_doi_components',model='median')} |
| 官方划分 | {metric('official')} | {metric('official',model='median')} |
| 完全留出硫化物并清除相联来源 | {metric('leave_chemistry_out:sulfide / thioanion')} | {metric('leave_chemistry_out:sulfide / thioanion',model='median')} |

组成特征消融见baseline_metrics.csv：官方集合中组成模型{metric('official','composition')}，加入cell并未改善。不能推广为结构无用：这只涉及便宜的cell元数据、一种模型和小数据集。随机/分组测试难度、测试样本和标签分布不同，误差差值不能全部归因于数据泄漏。跨化学类别测试亦不等于所有结构家族外推检验。

H01验证了两种归一化组成交集，清除所有与官方test相联的训练记录后，MAE由{purge[purge.setting.eq('official')].mae_dex.mean():.3f}变为{purge[purge.setting.eq('purged_official')].mae_dex.mean():.3f} dex。该单划分结果不足以证明已发表结论受实质影响。打乱训练标签负对照为{purge[purge.setting.eq('permuted_train_negative_control')].mae_dex.mean():.3f} dex。完整参数、逐条预测和种子均已保存。

## 第二数据集

Caltech表有{valid['external_dataset'].get('n_records')}条，按组成+论文配对得到{valid['external_dataset'].get('shared_composition_doi_groups')}个共有组，其中{valid['external_dataset'].get('shared_groups_abs_delta_gt_1dex')}组的两库中位数差>1 dex；用于定位原文复核，不能直接判某库错误。见cross_dataset_shared_sources.csv。同论文组中可能有不同样品与不同相，聚合会制造假差异。此数据与OBELiX共享文献来源，不构成独立验证。最低测量温度数值和缺失标记不足以证明某条标签来自直接室温测量。

## 下一项最有信息价值的检验

第二轮已开始回溯原先5个大差异组，详见focused_source_review.md；其中2组因组成待修正而退出严格集合。下一步需统一样品、实际温度、bulk/total、相、压片烧结、孔隙率、原文单位及CIF出处。在足够同条件重复组出现前，不训练复杂结构模型去解释所谓不可约误差。若差异消失，否定当前“结构信息缺口”的解释；若仍稳定存在，再用新增条件特征和来源外部数据测试其能否纠正材料排名。H11的公开迁移网络尚未开始计算。
''')
    write('publication_assessment.md','''# 学术价值评估

目前为Level 1前期审计/常规探索；尚未达到可主张的Level 2，更未达到Level 3或4。等级只按任务书用于自检，不替代同行评审。

已确认的可复核事实：数据删失、操作性组成交集、重复组差异、单模型外推失败。已知先前研究覆盖了多数总体问题，不能将这些复现包装成重大创新。

可能发展成论文的方向：以逐条原文条件和独立来源证明某种可重复的预测目标混淆，量化其如何改变材料排序，并提出有效且独立验证的修正。当前缺少条件标注、原子结构一致性证据、外部独立数据、跨结构家族的确认性评估和充分创新性检索。

未运行完整阶段五：系统多模型消融、全家族验证、来源层bootstrap、预测区间校准、确认性假设检验、多重比较控制及独立物理机制验证。未进行新合成、DFT或MD；未声称发现新材料。没有投稿、自动发布或远程推送。
''')
    write('research_log.md',f'''# 研究日志

2026-11-05（Asia/Shanghai）。Task 1–5。

环境：Apple Silicon arm64 / macOS 14.3.1 / Python 3.14.3 / 物理内存8 GiB。初查memory_pressure报告系统空闲比例32%，这是操作系统指标，不等于Python可独占内存；vm_stat显示压缩内存使用较多。pymatgen和psutil未安装。本轮用已有科学计算包和受限CIF元数据读取器完成，无需安装依赖；环境快照见experiments/environment.json。全程RF单线程。

数据：公开GitHub固定提交{SHA}，599条。下载manifest含原始文件SHA256。额外Caltech CSV哈希/URL/许可限制见validation_summary.json。原始数据保留，所有转换输出processed。

访问：沙箱初次DNS失败，获准curl联网后成功。RSC两篇HTML直连403；OBELiX arXiv v2全文可访问，McHaffie使用可核实摘要、索引表与公开CSV，明确没有读到完整全文。Materials Project主页403，没有访问私有/付费API。

实现修正：支持水合物*、方括号及全部空白字符；原先带制表符的合法配方恢复匹配，剩余{valid['external_dataset'].get('formula_matching_exclusions')}条含复合配方、晶相前缀或括号错误等情况，仅排除公式匹配并逐条记录。质量规则v2补全待核查备注；bulk/total子集改用各自列计算差异，最大组敏感性限定在实际严格集合内。少于2个组不输出退化bootstrap区间。原始标签未自动纠正。

试验：固定精确标签、组成/空间群组、跨DOI、1%晶格阈值；首轮检验seed=20261105、5000次组bootstrap；RF三种子17/42/2026、128棵树、min_samples_leaf=3、无调参；探索性查看官方测试集已记录，不再把它作为未使用的确认性测试集。配对、消融、全化学类别留出、质量筛选敏感性、最大极差敏感性及训练标签打乱负对照均实际运行。详细配置在experiments/*.json。

科学判断：不能识别因果机制，不存在已证实的新传输规律。已提出12项假设；按用户“继续”要求完成第二轮来源核查与混杂敏感性检验，见focused_source_review.md和experiments/focused_review_summary.json。新增证据不能证明静态原子结构不足或任一数据集普遍错误。
''')
    (ROOT/'paper/outline.md').write_text('''# 工作提纲（不是可投稿论文）

暂定问题：What exactly is predicted by structure-based electrolyte conductivity models?

1. 预测对象：直接室温bulk、total、外推值与材料级统计量。
2. 数据来源与许可、规范化材料身份、重复来源和删失。
3. 同条件重复样品的条件离散（当前数据尚不足）。
4. 防泄漏的来源/组成/结构家族评估及反证。
5. 新条件特征是否改善独立来源的材料排序。
6. 严格区分模型证据、机制解释与未验证假设。

任何结果与创新性均待下一轮核查；不撰写虚构成功摘要。
''',encoding='utf-8')
    print('Generated seven reports, 10-paper CSV, 12 hypotheses and paper outline.')
if __name__=='__main__':main()
