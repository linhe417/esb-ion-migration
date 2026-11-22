# 第 16 轮预先登记：C2 的外部验证（Kahle 2020 第一性原理 MD 扩散系数）

2026-11-12，用户批准（"开始"）。写于计算任何描述符与扩散系数的关系之前。只看过：结构数、温度分布、数据来源。

## 数据

- Kahle, Marcolongo & Marzari, EES 2020，Materials Cloud 10.24435/materialscloud:vg-ya，CC BY 4.0。
- 从 AiiDA 导出文件中只取出 data.json（78 MB 的片段），SHA-256 为 18a1c0e4…83cc1。
- 公开档案只包含第一性原理 MD 部分，不含约 900 个材料的 pinball 筛选结果：
  - 122 个起始结构（弛豫后的晶胞，来自 ICSD 65 个、COD 56 个）；
  - 200 组 Li 扩散系数；
  - 121 个结构有 1000 K 的数据，25 个还有 500、600、750 K 的数据。
- 这些结构是 Kahle 从 pinball 筛选中挑出的有希望的候选，快导体偏多。
- 与 Saravanan 的 UMA 数据集**完全独立**：方法是 DFT-MD 而不是 UMA-NEB，材料是 Kahle 自己选的。

## 目标

- 主目标：log10 D_Li(1000 K)，单位 cm²/s。同一结构有重复的取平均，非正值剔除并记录。
- 次要（描述性）：25 个有 4 个温度的结构，用 Arrhenius 拟合得到 Ea。

## 描述符（结构层面，都不需要 NEB；C2 的参数全部沿用第 15 轮冻结值：ρ = 1.5 Å，参考距离 d_eq，λ = 0.1）

- 跳跃对：晶胞内所有 Li–Li 对，距离 ≤ 6 Å，含周期镜像。
- 对一条跳跃 i→j：骨架为去掉 i 和 j 的完整结构，即 j 处为空位，与 UMA-NEB 的空位机理一致。按第 15 轮的公式计算 C2，参考距离用 S5 的 Li 截断。
- 快速实现：
  - 只取路径周围 6.5 Å 内的原子（用周期镜像加 KD 树）；
  - 截面 7 个，每个截面 81 个点（半径 0.15–1.5 Å，步长 0.15；方位角 45°）；
  - 对称等价的跳跃对只算一次：先按（Li 轨道对, 跳跃距离四舍五入到 0.001 Å, 中点到最近 6 个原子的距离四舍五入到 0.01 Å）分组。
  - **采用前提**：在第 15 轮的 3179 条 NEB 路径上，与原实现的 Spearman ρ ≥ 0.98。否则改用第 15 轮的原网格。
- **C2_3D**：使 C2 ≤ v 的跳跃能连通成三维周期网络的最小 v。用带周期偏移的并查集计算环的秩，秩为 3 即三维连通。
- 对照：
  - **Δd_3D**：作者的结构 Δd，用逐位一致的 dd_fast 计算，max_path_length = 7 Å，即作者的默认设置；
  - **hop_3D**：只用跳跃距离连通成三维网络的最小距离；
  - **Ec_3D**：只用库仑项时的渗流值，描述性。

## 检验

- 统计量：Spearman ρ(描述符, log D)，预期为负；按结构 bootstrap 5000 次，种子 61124。
- **主判定**：|ρ(C2_3D)| − |ρ(Δd_3D)| 的 95% 区间 > 0。
- 次要：
  - 快/慢分类的宏平均 AUC-PR，以 log D 的中位数为界；
  - 偏 Spearman ρ(C2_3D, log D | Δd_3D)；
  - 与 hop_3D 的比较。
- 7 Å 内不渗流的结构：该描述符取列最大值并记录次数，与第 10 轮相同。

## 解释边界

- 样本只有 121 个，而且偏向快导体，数值范围较窄，相关系数会因此被压低。
- 1000 K 的扩散系数不是室温电导率。
- Kahle 的 DFT 泛函和 MD 设置与 UMA 不同，这正是独立验证的意义所在。

## Results (2026-11-12)

- Fast C2 validation PASSED: Spearman 0.998 vs the round-15 implementation on 3179 paths (per ion 0.9975–0.9991).
- Diffusion→structure mapping: 200/200 label formulas match the structure formula.
- 121 structures have D(1000 K); 36 have D ≤ 0 (non-diffusive within the FPMD time) and were dropped per protocol, leaving 85.
- Non-percolating within the cutoff: C2/Ec/hop 15 (6 Å), Δd 6 (7 Å); set to column max.
- **PRIMARY FAILED.** ρ with log D(1000 K):
  - C2_3D +0.08 [−0.15, 0.31]; Δd_3D +0.10 [−0.12, 0.32]; hop_3D +0.26 [0.03, 0.48]; Ec_3D −0.10 [−0.34, 0.14];
  - |ρ(C2)| − |ρ(Δd)| = −0.02 [−0.13, 0.11];
  - all near zero, and the barrier-type descriptors have the wrong sign;
  - median-split AUC 45–57.
- Post hoc (not pre-registered), diffusive vs non-diffusive (D ≤ 0) at 1000 K, ROC-AUC [95%]:
  - Ec_3D 0.66 [0.54, 0.77] (MWU p = 0.010);
  - C2_3D 0.61 [0.49, 0.72];
  - Δd_3D 0.55 [0.43, 0.67];
  - hop_3D 0.51 [0.39, 0.64].
- Descriptive Ea subset (n = 17): ρ 0.08–0.20 for all descriptors.
