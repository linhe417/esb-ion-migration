# 第 10 轮预先登记：Δd 在实验数据上有没有信息

2026-11-11 固定。写于计算任何 Δd 之前。之后的任何改动都要另记在"偏离记录"里，并说明理由。

## 问题

Saravanan 等（Adv. Mater. 2026, doi 10.1002/adma.75410）提出的结构 Δd，只在 UMA-NEB 计算势垒和少量文献活化能上验证过。本轮回答两个问题：

1. 在本项目的实验数据上，Δd 能不能区分快、慢导体？
2. 相对第 6–9 轮的对照模型，Δd 能不能提供增量信息？

## Δd 的计算

- 使用作者代码 `dc_core.py`（GitHub Rama-MSE-UMD/Distance-contraction-descriptor，commit 4df540b，MIT 许可），不做任何修改。
  - 参数：迁移离子 Li，`max_path_length=7`，`nimages=5`，参考距离用 `path` 方案（论文正文所用）。
  - 环境：`experiments/dd_venv`，pymatgen 2025.6.14。
- 输入结构：`data/processed/physical_integer_v1/structures` 中状态为 unchanged 或 repaired 的整数占位结构，每条记录 3 个种子。
  - 不使用 M3GNet 排序。原因：用户已暂停 MLIP 相关工作。
  - 这与论文的做法不同：论文从 1 万种随机排列中，用 M3GNet 挑能量最低的一种。
  - 不可修复的 47 条不纳入。
- 每条记录的特征是 3 个种子的平均值。如果某个种子计算失败，就用其余种子的平均。3 个种子都失败的记录排除，并在报告中列出。
- 渗流不成立的处理：如果某个种子在 7 Å 路径集合内达不到 3D（或 2D）渗流，就把该种子的 `dd_3D`（或 `dd_2D`）设为全样本该列观测到的最大值，即"最堵"，同时 `dd_pass=0`，并报告这类记录的数量。这条在看到 Δd 数值之前补充。
- 候选特征固定为 3 个：
  - `dd_3D`：结构 Δd，3D 渗流
  - `dd_2D`：结构 Δd，2D 渗流
  - `dd_pass`：`dd_3D < 0.65 Å`，即论文的筛选阈值

## 样本、目标与划分

- 样本：第 7 轮清洗后的结构样本（`experiments/paper_factors_round7_clean/cohort_features.csv`，210 条），取修复后能用的 163 条。
- 目标 A：log₁₀ σ（S/cm）。
- 目标 B：实验活化能，即该文件中的 `Arrhenius Barrier (eV)` 列，取有值的记录。
- 划分、模型、种子、指标都与第 6–9 轮相同：
  - 按组成 + DOI 传递分组做五折，种子 17、42、2026
  - 模型 RF、XGBoost、Ridge，不调参
  - 指标为组等权增益，5000 次组 bootstrap

## 检验（全部在看到 Δd 数值之前固定）

**T0 复现检查。** 用作者自带的 6 个样例结构，和论文报告的值对比：

| 结构 | 论文值 |
|---|---:|
| LLZO 942733 | 0.29 Å |
| LYC 29962 | 0.50 Å |
| LiTi₂(PO₄)₃ 18640 | 0.49 Å |
| Na₃PS₄ 230141 | 0.44 Å |
| Na-NASICON 1529809 | 0.57 Å |
| NaTiPO₅ 39248 | 0.56 Å |

偏差在 0.03 Å 以内算一致。不一致也照常报告，但会在报告中说明。

**T1 排序与分类，只用 Δd 本身，不拟合模型。**
- `dd_3D` 与 log σ、与活化能的 Spearman 相关，用组 bootstrap 给 95% 区间。
- 快、慢分类：快的定义为 σ ≥ 1e-4 S/cm。用 −`dd_3D` 作为得分，计算宏平均 AUC-PR（与论文定义相同），并与随机基线比较。
- 对照：用本项目已有的渗流半径 `r_3D_A`，它和论文中的 bottleneck radius 类似，做同样的计算。
- 判定："Δd 有排序信号"的条件是 Spearman 区间不含 0，且方向符合物理预期，即 Δd 越大，σ 越低、活化能越高。

**T2 0.65 Å 阈值。** 报告快导体中通过阈值的比例（召回率），以及通过阈值的材料中快导体的比例（精确率）。

**T3 增量检验。**
- 对照模型：`controls` = 组成分数 + 4 个几何量 + 化学类别，与第 9 轮相同。
- 3 个候选模式：`controls+dd_3D`、`controls+dd_2D`、`controls+dd_3D+dd_pass`。
- 3 个模型 × 3 个模式 = 9 项比较，用 Bonferroni 加宽（ncomp=9）。目标 A、B 各做一套。
- 另外报告 `dd_only`（只用 Δd 和化学类别）相对中位数基线的结果，作为描述性信息，不计入通过判断。
- 判定："Δd 有增量"的条件是至少 2 个模型的加宽下限大于 0，且方向一致。只有 1 个模型通过，只算线索。

## 解释边界

- 本轮的结构不是论文用的 M3GNet 最低能排序，掺杂成分也与 ICSD 母体不同。所以阴性结果不能说明"Δd 无效"，只能说明"在这套实验数据和结构上没有可见增益"。
- Δd 不考虑载流子浓度、掺杂、晶界和体相/总电导率口径，而实验 σ 受这些因素影响很大。
- 这是探索性分析。任何阳性结果都需要在新数据上重新确认。

## 偏离记录

**D1（2026-11-11，T0 运行后，尚未计算任何队列结构）：T0 的参考值对应关系写错了。**
- 论文表 1 中 Na₃PS₄ 的 0.44 Å 对应 ICSD 131850，NaTiPO₅ 的 0.56 Å 对应 ICSD 59284。这两个值都不属于作者仓库里的样例 230141 和 39248，所以这两项不是同一结构的比较，只能作参考。
- LLZO、LYC、Li-NASICON 的论文值，正文没有给出 ICSD 号，我们的对应关系是假设的。
- 样例 1529809 的 CIF 中有占位率 1.01 的位点，pymatgen 2025.6.14 拒绝读取，因此无法复现。

**T0 结果**（3D 结构 Δd，单位 Å）：

| 结构 | 本次计算 | 论文值 | 说明 |
|---|---:|---:|---|
| LLZO 942733 | 0.304 | 0.29 | 一致 |
| LYC 29962 | 0.631 | 0.50 | 不一致。论文方法部分说明：当相邻八面体位点被不动离子占据时，自动路径会错误地给出 O–O 直连，因此对 LYC 等材料是手工构造 O–T–O 路径的 |
| LiTi₂(PO₄)₃ 18640 | 0.809 | 0.49 | 不一致。见下方 D2 |
| Na₃PS₄ 230141 | 0.516（2D 0.425） | 0.44（不同 ICSD） | 不是同一结构 |
| NaTiPO₅ 39248 | 0.532 | 0.56（不同 ICSD） | 不是同一结构 |

**D2：作者公开的代码只把结构中已经列出的迁移离子位点当作跳跃端点。**
- 论文的数据流程（Methods 4.1 第 3 步）会用 M3GNet 在空隙网格上寻找空位点，公开代码没有这一步。
- 因此，对于真实路径要经过未列出的空位点的结构，例如 NASICON 的 M1→M2→M1，公开代码会高估 Δd。
- 本项目的整数占位结构只保留了被占据的 Li 位点，部分占位体系的空位点没有列出，所以同样受这个问题影响。而部分占位又与快离子导电相关，这会让 Δd 系统性地把无序的快导体判得偏慢。
- 主分析仍按原方案进行。结果解释时必须考虑这一点。

**D3 (2026-11-11, compute-time probe, cohort results not yet analysed).** The vendor code took 4955 s (2719 unique paths, P1 symmetry) on the smallest cohort structure, 235207_s17 (94 atoms). At this rate the full 489-structure run is not feasible. The single result is kept in `dd/`, but statistics wait until the whole cohort is computed.

**D4 (2026-11-11, before computing the cohort): switch to a validated fast port for the computation; the algorithm is unchanged.**
- Reason: at the D3 speed the full run was infeasible. The user chose option A.
- `src/dd_fast.py` is a faithful re-implementation of `dc_core.run_pipeline` (path reference). Decision rules, parameters and the pair order are all unchanged.
- Speed-ups:
  - The framework neighbour search is done once and reused, instead of hundreds of pymatgen searches per path.
  - Trial directions and trial offsets are evaluated as arrays.
  - Symmetry matching is vectorised.
  - Percolation is found by bisection (adding paths can only increase connectivity).
  - The duplicate-pair set is reproduced with equivalent keys.
  - Oxidation-state guesses are cached by composition.
- Every quantity that enters a comparison is computed with the same floating-point operations as the vendor code.
- Validation (`experiments/dd_round10/port_validation/report.json`): the 5 T0 samples that parse (Li, Na; 18–725 paths) plus cohort structure 235207_s17 (P1, 2719 paths). On all of them, every path value (overall / cation / anion) and every dimensional Δd is bitwise identical to the vendor code. The unreadable sample 1529809 fails the same way in both. Speed: 235207_s17 went from 4955 s to 12–26 s.
- Additional check: 2 more cohort structures from different chemistry classes are being run with the vendor code (254046_s17 oxide, Se_Sn000_s17 halide). If either is not bitwise identical, stop and investigate. Do not use the port results until then.
- Cohort results go to `dd_fast/`. The evaluation script reads that directory. Nothing else (features, tests, decision rules) changes.
- Additional check result (2026-11-11 23:33): 254046_s17 (151 paths; vendor 164 s, port 2.4 s) and Se_Sn000_s17 (1113 paths; vendor 530 s, port 10.3 s). Both are bitwise identical to the vendor code on all path values and dimensional Δd. The port results can be used.

**D5 (2026-11-12, at 111/489 structures, before any statistics): oxidation-state guessing replaced with an exact fast implementation.**
- Reason: pymatgen `Composition.oxi_state_guesses()` exhaustively enumerates combinations over the full supercell composition. For compositions such as Li64Si32N64 or Li24Zn24P24S96 this is ~1e7 combinations per element, 10–60 min per structure. The vendor code is just as slow.
- `src/fast_oxi_guess.py` computes the same result by dynamic programming: the possible sums in first-appearance order, and the highest score for each sum (scores are ICSD occurrence integers, so the computation is exact). The final charge-balance search and the stable ranking then follow pymatgen exactly.
- Validation (`port_validation/oxi_guess_check.json`):
  - 400 random element-level cases identical to the brute-force enumeration (both order and scores);
  - 500 random compositions identical to `oxi_state_guesses()[0]`;
  - all 95 cohort compositions already computed with the real pymatgen identical.
- Only the speed changes; the oxidation states are identical. The 111 finished results are kept, and computation resumes from the remaining structures.
- D5 follow-up: the first restart ran in `-I` mode, so the new module could not be imported and 102 structures with compositions not yet in the cache failed (ModuleNotFoundError). The values of those structures were never computed, so no wrong result was produced. After the import path was fixed, the 102 error records were deleted and recomputed. The 274 successful results are unaffected.

## Results (2026-11-12, see reports/round10_dd_descriptor.md)

- T1: ρ(dd_3D, log σ) = −0.239 [−0.417, 0.087], macro AUC-PR 58.7 [46.9, 70.7]; activation energy ρ = 0.060 [−0.236, 0.220]. Not passed.
- T2: 115/163 pass the 0.65 Å threshold; recall 80.5%, precision 57.4% (base rate 50.3%).
- T3: 0 of 18 comparisons have a widened lower bound > 0. No increment.
- Exploratory (not pre-registered): the D2-predicted bias does not appear (repaired structures have lower Δd); within sulfides ρ = −0.41 [−0.61, −0.01], uncorrected for multiple subgroups, so it counts only as a lead.

## E3 分来源检验（探索性；2026-11-12 用户提出，写于计算之前）

用户的假设：结果不好是因为数据集本身有问题，应该用各个独立整理的数据库分开检验。

- 事实：第 10 轮的 163 条记录和标签全部来自 OBELiX，没有混合其他库。E3 的做法是：Δd 不变，标签分别换成每个库自己对同一组成的室温电导率。
- 来源与入选条件（都来自 `data/processed/unified/measurement_records.csv`）：
  - OBELiX：第 10 轮原标签（第 7 轮审计过）；
  - LiIon、McHaffie：`eligible_reported_rt_candidate`（精确数值、室温或 15–35 °C、无质量标记）；
  - Laskowski：报告室温、精确数值、质量标记只有"二手转录未核实"或"DOI 缺失"的记录。这个库是未核实转录，只作参照。
- 组成匹配：元素集合相同，且每种元素的原子分数之差 ≤ 0.001。一条队列记录对应多条来源记录时，取 log σ 的中位数。
- 两种口径：
  - (a) 全部匹配记录；
  - (b) 只用与队列记录 DOI 不同的来源记录，即另一篇论文的独立测量。
- 统计：ρ(dd_3D, log σ_S) 与宏平均 AUC-PR（快导体：σ ≥ 1e-4 S/cm），按 leakage_group_id 做 5000 次组 bootstrap，种子与第 10 轮相同。同一子集上同时给出 OBELiX 标签的 ρ，用来区分"标签不同"和"子集不同"。
- 多重比较：4 个来源 × 2 种口径 = 8 项。只有 Bonferroni 区间（1 − 0.05/8）不含 0 才算该来源有信号。
- 另报各库与 OBELiX 标签的一致性：Spearman 和 |Δ log σ| 中位数，同 DOI 与不同 DOI 分开报告。
- 由于第 10 轮的整体结果已知，E3 只能作探索性解释，不改变第 10 轮的判定。

**E3 result (2026-11-12):** none of the 8 per-source tests has a Bonferroni (or 95%) interval excluding 0. ρ(dd_3D, label):
- LiIon −0.07 / +0.01;
- McHaffie −0.27 / −0.33;
- Laskowski −0.20 / −0.16;
- OBELiX labels on the same subsets −0.24 to −0.29.

Same-paper values agree across databases (median |Δ| 0.00–0.01 dex). Different-paper measurements of the same composition agree only at ρ 0.43–0.77, with 8–14 records > 1 dex apart, mostly from phase or processing differences. Details are in reports/round10_dd_descriptor.md §5.
