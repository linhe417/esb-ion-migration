# 第 17 轮：复现 Δd 论文中不需要额外算力的分析，对比 C2

2026-11-12，用户批准（"做一下"）。写于计算之前。

## 17a 结构层面验证（预先登记的主检验）

- 样本：S4 与我们 382 个 NEB 结构重合的 113 个结构（Li 37、K 34、Mg 23、Na 19），其中 106 个有有限的三维能垒。
- 目标：S4 的 `3D_barrier`，即作者用 UMA-NEB 算出的、连通成三维网络所需的最低能垒。
- 描述符：
  - **C2_3D**：用第 16 轮的快速 C2 管线计算，参数冻结（ρ = 1.5 Å，d_eq，λ = 0.1）。结构是 14b 中由 NEB 初态加回空位得到的完整超胞；跳跃对的距离 ≤ 7 Å，与 Δd 的默认值一致；S5 截断和 q_m 按各离子取值。
  - **Δd_3D(作者)**：S4 中作者给出的 `Predicted path distance deviation (without Li sublattice) 3D`；
  - **Δd_3D(dd_fast)**：14b 中逐位一致的移植版在同一结构上的结果，用来核对；
  - **hop_3D**：只用跳跃距离计算的渗流值。
- 统计量：Spearman ρ(描述符, 3D_barrier)。
  - 主统计量：四种离子合并后的 ρ，按结构 bootstrap 5000 次，种子 61126；
  - 同时分离子报告。
  - 注意：不同离子的能垒尺度不同，合并会掺进离子之间的差异，所以另报**离子内平均 ρ**（各离子 ρ 按结构数加权平均）。
- **主判定**：离子内平均的 ρ(C2_3D) − ρ(Δd_3D 作者) 的 95% 区间 > 0，判为 C2 更强；< 0 判为 Δd 更强；否则打平。
- 不渗流的结构：取该列最大值，记录次数。

## 17b 过渡态位置预测（描述性）

- 3179 条路径。真实过渡态 = NEB 能量最高图像中迁移离子的位置。
- 预测方法：
  - C2：最高截面上的能量最低点；
  - Δd_lin：直线路径上挤压最严重的点；
  - 基线：直线路径的中点。
- 指标：预测点到真实过渡态的距离（Å），分离子报告中位数。
- 作者的 dd_fast 过渡态位置没有输出，不参与比较。

## 17c 传统描述符逐个对比（类似论文图 2，描述性）

在发现子集上（目标为作者的 KRA），对 S1 中每个描述符，以及 C2 和跳跃距离，计算单个描述符的宏平均 AUC-PR 和 Spearman ρ，分离子报告。方向取能让 ρ 为正的符号（只用于描述）。

## 17d 过渡态形式对比 KRA 形式，以及 Δd 的分量（描述性）

17c 的表格已经包含 S1 中 -TS 与 -KRA 两种形式，以及 Δd 的阳离子、阴离子、骨架阳离子分量，单独摘出来比较。

## Results (2026-11-12)

**17a structure level** (n = 100 after excluding 1 ion mismatch and 12 S4 entries marked "Error").
- Check: our dd_fast Δd_3D vs the authors' S4 Δd_3D, ρ 0.86–0.96.
- **PRIMARY = tie.** Within-ion ρ(C2_3D) − ρ(Δd_3D author) = +0.08 [−0.11, 0.25].
  - Within-ion ρ [95%]: C2 0.52 [0.34, 0.65]; Δd (author) 0.44 [0.24, 0.61]; Δd (dd_fast) 0.45; Ec 0.41; hop 0.36.
  - Per ion, C2 vs Δd(author): K 0.68 vs 0.51, Li 0.62 vs 0.68, Mg 0.02 vs −0.03, Na 0.65 vs 0.47.
  - Pooled across ions: C2 0.48, Δd 0.35, Ec 0.60. Pooling is inflated by between-ion scale differences; only Ec and C2 carry the q_m factor.

**17b TS location**, median error vs the NEB TS:
- C2 0.42–0.58 Å; Δd_lin 0.65–0.74 Å; straight-line midpoint 0.48–0.65 Å.
- The NEB TS lies 0.38–0.47 Å off the straight line (median).

**17c single descriptors** (discovery subset, 49 descriptors):
- C2 ranks 1st by mean AUC (80.4); the authors' Δd is 2nd (79.8).
- Caveat: C2's 2 parameters were selected on a dev set that contains this subset.

**17d**:
- Δd cation component 77.3 vs full 79.8; the anion component is weak (64.2).
- The TS form beats the KRA form for distance deviation (76.4 vs 69.6) and total BVSE (71.0 vs 69.3); KRA is better for BVSE-cation (76.5 vs 71.1).
