# 第 13 轮预先登记：可迁移的离子迁移描述符（阶段 0：不需要 NEB 的 Δd 与跨离子迁移）

2026-11-12，用户批准（"直接做"）。写于计算任何描述符之前。

## 背景与问题

- Saravanan & Mo（2026）在 S1 里报告的描述符，包括 Δd，全部是在 UMA-NEB 过渡态上计算的。论文方法 4.3 节写明："evaluated either at the TS … or in KRA formulation"。这些量要先跑 NEB 才能得到，不能用来做快速筛选。
- 本阶段回答三个问题：
  - Q1：只用初态和终态、沿直线路径计算的 Δd，不需要 NEB，相比过渡态上的 Δd 损失多少？
  - Q2：哪些描述符能在 Li、Na、K、Mg 之间迁移？
  - Q3：按迁移离子半径归一化，能不能改善迁移？

## 数据

- 来源：figshare NEB 包（383 个结构、3195 条路径、每条 7 个图像），结构和能量出自同一次计算。迁移离子的种类由结构在 S1 中所属的表（Li/Na/K/Mg）决定。迁移的原子是该元素中首尾图像位移最大的那个。
- 不使用 S1 的能垒数值：S1 的行顺序与路径编号对不上，而且约一半结构的 KRA 与能量文件不一致。S1 只用于核对我们自己的 Δd 实现（见 V1）。
- 目标：E_KRA = max(E₀…E₆) − (E₀ + E₆)/2。
- 排除规则（预先写定）：
  - E_KRA > 4 eV（S1 中最大约为 3 eV；更大的值视为 NEB 失败）；
  - 跳跃距离 > 7 Å；
  - 迁移原子在中间图像中与任何原子的距离 < 0.8 Å。

## 描述符（每条路径）

- 记号：r_ion 为迁移离子半径（Shannon，CN6：Li⁺ 0.76、Na⁺ 1.02、K⁺ 1.38、Mg²⁺ 0.72 Å）。阴离子 = O, S, Se, Te, F, Cl, Br, I, N。d_j(x) 为迁移离子在位置 x 时到元素 j 的最近距离，迁移离子自身除外。
- **dd_TS**（需要 NEB，用于核对）：在能量最高的图像上计算 Δd = max_j [ (d_j(IS) + d_j(FS))/2 − d_j(TS) ]，对所有元素取最大。另报只取阳离子和只取阴离子的版本。
- **dd_lin**（不需要 NEB）：骨架固定为初态（图像 0）。迁移离子从初态位置沿直线移动到终态位置（终态位置取图像 6，按最小镜像）。在 21 个等分点上计算 d_j，取 Δd = max_j [ (d_j(0) + d_j(1))/2 − min_s d_j(s) ]。同样另报阳离子和阴离子版本。
- **ndd_lin** = dd_lin / r_ion。
- **overlap_lin** = max_s max_j [ (r_ion + r_j) − d_j(s) ] / (r_ion + r_j)。阴离子用 Shannon 阴离子半径（O²⁻ 1.40、S²⁻ 1.84、Se²⁻ 1.98、Te²⁻ 2.21、F⁻ 1.33、Cl⁻ 1.81、Br⁻ 1.96、I⁻ 2.20、N³⁻ 1.46），阳离子用 pymatgen 的 average_ionic_radius。
- **hop_A**：跳跃距离。

## 检验

- **V1 实现核对**：在 S1 与能量文件的 KRA 集合一致的结构上（约 209 个），比较我们的 dd_TS 与 S1 的 `dd(TS_d),all`，两边都按数值排序后配对，报告相关系数和 MAE。若相关系数 < 0.9，说明我们的实现与作者不同，在结果中明确说明。
- **Q1**：分离子计算 Spearman ρ(描述符, E_KRA) 和宏平均 AUC-PR。低能垒阈值：Li/Na/K 为 0.5 eV，Mg 为 1.5 eV（与论文相同）。按结构做 bootstrap 5000 次，种子 61113。比较 dd_lin 与 dd_TS 的差值，区间也按结构 bootstrap 得到。
- **Q2/Q3 迁移**：对每个描述符做"留一离子"检验：在其余三种离子上拟合 E_KRA = a + b·描述符，预测留出的离子，报告 MAE；作为参照，同时报告在该离子上自身拟合的 MAE（"自拟合"）。迁移损失 = 留一离子 MAE − 自拟合 MAE。Q3 比较 ndd_lin 与 dd_lin 的迁移损失。
- **判定**：
  - Q1："不需要 NEB 的版本基本保留信息" = 四种离子的 ρ 损失都 < 0.1。
  - Q3："归一化改善迁移" = 四种离子中至少三种的迁移损失变小。
  - 阶段 0 是诊断性的，不宣称发现新描述符。

## 解释边界

- 能垒来自 UMA-MLIP，相对 DFT 有约 0.07–0.08 eV 的误差（S6）。
- dd_lin 中骨架固定在含空位的弛豫初态，没有过渡态时的局部弛豫。这正是"不需要 NEB"的代价。
- 383 个结构是作者挑选的。

## 补充 E1（事后，2026-11-12，在看到阶段 0 结果之后写下）

- 阶段 0 发现两件事：
  - 简单的跳跃距离 hop_A 与 E_KRA 的相关，和各种 Δd 一样强。
  - 我们实现的 dd_TS 与 S1 的 `dd(TS_d),all` 相关只有 0.12–0.48。原因是论文用的参考距离是两端截断半径内所有邻居的平均距离，而且过渡态时骨架用未弛豫位置；我们用的是最近邻距离和弛豫后的骨架，两者不是同一个量。
- 为了用作者自己的 Δd 和能垒做公平比较，只用 S1 能垒集合与能量文件一致（差值 ≤ 2 meV）的结构。在这些结构内，按能垒排序把 S1 的行与路径配对；能垒相同的路径通常是对称等价的，配对误差可以忽略。
- 比较对象（分离子，按结构 bootstrap 5000 次）：
  - 作者 Δd（`dd(TS_d),all`）、hop_A、dd_lin 各自与能垒的 Spearman ρ 和宏平均 AUC-PR；
  - ρ(作者 Δd, hop_A)；
  - 作者 Δd 扣除 hop_A 后与能垒的偏 Spearman ρ（秩残差法）。
- 这是事后检验，只作描述，不作为发现，并在报告中明确说明。
- 局限：可比较的子集以对称跳跃为主，不是全部路径。

## Results (2026-11-12)

Phase 0 (all 3179 usable paths, our KRA from the image energies, our descriptors):
- 16 paths excluded: 8 ambiguous ion sheet, 8 with min distance < 0.8 Å.
- V1 failed: our dd_TS vs S1 Δd Pearson 0.12–0.48. Definitions differ: the paper uses the average neighbour distance within cutoffs as reference and an unrelaxed framework at the TS. So the pre-registered Q1 ("dd_lin loses < 0.1 vs dd_TS": true) compares against OUR dd_TS, not the authors' Δd.
- Q3 (normalisation by r_ion improves transfer in ≥ 3 ions): true. ndd_lin transfer MAE is better than dd_lin for K, Mg and Na and worse for Li.

E1 (post hoc; matched subset of 209 structures / 822 paths where the S1 KRA set equals ours):
- Authors' Δd AUC-PR: K 80.5, Li 76.8, Mg 80.5, Na 81.2. It transfers across ions, reproducing the paper.
- Hop length AUC-PR: K 90.5, Li 72.5, Mg 68.9, Na 55.8. Strong for K, weak for Na and Mg.
- Δd given hop (partial ρ): 0.33–0.58, all CIs exclude 0.
- Hop given Δd (partial ρ): K 0.50 [0.27, 0.71], Li 0.20 [0.02, 0.41], Mg and Na ~0.
- Our linear NEB-free dd_lin falls well below the authors' Δd for Na (ρ 0.26 vs 0.61) and Mg (0.31 vs 0.43).

## E2 (post hoc, 2026-11-12): what does Δd miss? (matched subset, authors' KRA and descriptors)

- **Ceiling for lattice response.** True NEB channel expansion vs barrier, partial ρ given Δd:
  - Li 0.09 [−0.08, 0.26], Na 0.15 [−0.15, 0.46], K 0.24 [0.05, 0.40], Mg 0.24 [−0.01, 0.48].
  - Grouped-CV logistic AUC, Δd alone → Δd + Δrc: Li 74.6 → 75.2, Na 76.3 → 75.1, K 75.1 → 77.3, Mg 68.5 → 69.5.
  - So even the true lattice response adds ≤ 2 AUC points beyond Δd.
- **Residual screen.** 188 tests: every numeric S1 column plus hop length, partial ρ with Ea_KRA given Δd, per ion; Bonferroni with n = structures.
  - BVSE-cation-KRA is consistently high: K 0.48, Li 0.58, Mg 0.70, Na 0.49. It passes Bonferroni for Li and K.
  - Bottleneck radius-TS: −0.31 to −0.38.
  - Output: experiments/transfer_desc/E2_residual_screen.csv.
- **Interpretation.** Δd misses charge-weighted (electrostatic) cation repulsion, not lattice relaxation.
- **Status.** Exploratory, found on the matched subset. Needs pre-registered confirmation:
  - recompute a BVSE/Coulomb cation term ourselves, at the NEB TS (validate against S1) and at a geometric TS guess (NEB-free);
  - test on the unmatched paths, about half of all paths, scored with our own KRA, as a held-out set.
