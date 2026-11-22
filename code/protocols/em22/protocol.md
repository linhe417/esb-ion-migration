# 第 22 轮预先登记：跨离子独立检验（文献 DFT-NEB 迁移能垒数据集）

2026-11-12，用户批准（"跨离子的独立检验"）。写于计算任何描述符之前。写之前只看过数据概况：离子计数、交换关联泛函、晶体类别、能垒分布、跳跃长度。ESB 按规格书 v1.0（`experiments/esb_spec/ESB_spec_v1.md`），不调参。

## 数据

- Devi, Balasubramanian, Butler, Sai Gautam, *Sci. Data* 12, 1922 (2025), doi 10.1038/s41597-025-06196-x。
- Zenodo 10.5281/zenodo.17240095，版本 V_1.0，CC-BY-4.0。
- 文件 `data/external/em_dataset/EM-COMPLETE-DATASET-WITH-METADATA.json`：
  - SHA-256 1fae0e22f837e33cf1384ef5624a920d383565d9100714ca8b42e7bade974e2b；
  - MD5 与 Zenodo 一致。
- 共 621 条文献 DFT-NEB 能垒 E_m（`target`）。每条附 NEB 初态和终态的弛豫结构：迁移离子在起点，终点为空位；终态则相反。
- 数据来自不同论文，DFT 设置不统一，共 4 种：GGA 547 条、GGA+U 45 条、SCAN 19 条、LDA 10 条。大部分是电极材料。
- 这套数据与 Δd 论文的 UMA-NEB 数据、LiTraj 数据都互相独立。

## 纳入规则

- 迁移离子取初态与终态之间位移最大的原子，要求同时满足：
  - 两个结构的元素序列相同；
  - 该原子是嵌入离子（Li、Na、K、Mg、Ca、Zn、Al、Rb、Sr）；
  - 位移 ≥ 0.5 Å；
  - 其余原子的最大位移 < 1.5 Å，否则怀疑原子顺序被重排；
  - 初态中，终点位置 1.0 Å 以内没有其他原子。
- **主检验只用 Li、Na、K、Mg。** 规格书 v1.0 只为这四种离子定义了 q_m 和作者 S5 的截断距离。
- Ca、Zn 等其他离子没有 S5 截断距离，所以没有空间位阻项，也不能计算 Δd。这些离子只做探索性分析，只报告静电项和跳跃长度。

## 描述符（全部不需要 NEB）

- **ESB**：按规格书 v1.0。
  - 骨架取 NEB 初态去掉迁移离子；其他同种离子作为阳离子保留。
  - 形式电荷用 dd_fast 的氧化态猜测，以补全终点后的完整成分为准。
  - q_m 取 Li/Na/K = 1，Mg = 2。
  - d_eq 用对应离子的 S5 截断距离。
- **Δd@ESB-TS**：在 ESB 预测的过渡态位置计算的 Δd，参考距离用 "mean" 定义（第 18 轮冻结）。
- **结合版**：ESB 与 Δd@ESB-TS 在离子内排名的平均值。
- **作者的筛选版 Δd**：dd_fast，即逐位复现的作者代码，默认参数，在补全终点后的完整结构上计算。用分数坐标把 dd_fast 的跳跃对匹配到本数据的跳跃上，容差 0.3 Å，方法同第 14b 轮。
- **Δd_lin**：沿直线路径计算的 Δd，参考距离同为 "mean" 定义，只作描述。
- **跳跃长度**、ESB 只保留静电项、ESB 只保留空间位阻项：用于消融，只作描述。

## 统计

- 目标：文献 E_m，按原值使用。
- 主统计量是离子内 Spearman ρ。合并时用离子内 ρ 按条数加权平均，不把不同离子的数据混在一起算相关。
- 置信区间：按体系（`sys_name`）整群 bootstrap 5000 次，种子 61170，取 95% 区间。
- 另报宏平均 AUC-PR，低能垒阈值沿用之前的设定：Li/Na/K 0.5 eV，Mg 1.5 eV。

## 判定

- **H1（对比 Δd）**：在 dd_fast 能匹配上的路径上，离子内加权 ρ(ESB) − ρ(作者筛选版 Δd) 的 95% 区间 > 0。
- **H2（跨离子泛化）**：ESB 的离子内 ρ 的 95% 区间 > 0，在 4 种离子中至少 3 种成立。
- **H3（不只是跳跃长度）**：离子内加权 ρ(ESB) − ρ(跳跃长度) 的 95% 区间 > 0。

描述性分析：
- 结合版、Δd@ESB-TS、Δd_lin；
- 消融（只保留静电项、只保留空间位阻项）；
- 子集：只用 GGA 的条目；含与不含易变价过渡金属；去掉与 UMA 开发集成分重合的条目；
- Ca/Zn 等离子的探索性结果。

## 已知风险

- 能垒来自不同论文，噪声大，相关系数的上限会被压低。
- 文献 E_m 可能是从初态算起的正向能垒，而 ESB 是 KRA 形式，即端点取平均。
- 电极材料含有混合价态，形式电荷只是平均值。
- K 只有约 36 条，区间会很宽。

## Deviation D1 (recorded after the run, before interpretation)

- The pre-registered cluster variable `sys_name` turned out to be unique per entry (it carries a path suffix, e.g. `Li2MnO3_4`). The bootstrap was therefore effectively per entry.
- We additionally report the bootstrap clustered by pristine composition (275 clusters; `python -m src.em22 composition` → `*_bycomp` files). Both versions give the same verdicts. The composition-cluster intervals are the ones quoted below.

## Results (2026-11-13)

- 621 entries; 608 usable (9 possible reorderings, 3 non-intercalant movers, 1 occupied destination). Main set 424: Li 173, Na 108, Mg 107, K 36; 275 compositions.
- dd_fast: 413 matched, 8 unmatched, 3 with no hop pairs. 17 entries share a composition with the UMA development structures.
- **H1 PASSED.** Pooled within-ion ρ: ESB 0.41 vs authors' screening Δd 0.19 (matched paths). Difference +0.23 [0.13, 0.33]; per-entry bootstrap [0.13, 0.32].
- **H2 PASSED (3/4).** ESB ρ [95%]:
  - Li 0.37 [0.18, 0.52];
  - Na 0.34 [0.11, 0.56];
  - Mg 0.62 [0.45, 0.76];
  - K 0.28 [−0.07, 0.57], n = 36.
- **H3 PASSED.** ESB − hop length = +0.39 [0.27, 0.50]. Hop length alone ρ = 0.03.
- Descriptive (pooled ρ):
  - combo 0.40; Δd@ESB-TS 0.32; Δd_lin 0.27;
  - electrostatic-only 0.43; steric-only 0.35.
  - Δd beats ESB only for K (0.36 vs 0.28).
  - Subsets (ESB): GGA-only 0.46 (n 377); redox-TM 0.37; no redox-TM 0.37; not in UMA dev compositions 0.41.
- Exploratory, electrostatic term only (no S5 cutoffs): Ca ρ 0.41 (n 146), Zn 0.36 (n 22).
