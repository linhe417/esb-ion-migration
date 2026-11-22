# 第 25 轮：ESB 各部分、各种情况、优化后的结果（四套数据统一）

2026-11-13，用户要求（"有做 esb 各部分的结果嘛，有做各种情况下的结果嘛，优化后的结果嘛，都要做"）。写于计算之前。

本轮全部是**描述性 / 事后分析**，不设新的确证假设。
- 规格书 v1.0（ρ = 1.5 Å，λ = 0.1，最小最大路径）保持冻结。
- 本轮调出的任何参数都**不替换 v1.0**。如要采用，必须在新的独立数据上重新检验。

## 数据（四套）

| 代号 | 数据 | 目标 | 离子 | 整群单位 | Δd 基线 |
|---|---|---|---|---|---|
| UMA-final | 作者 UMA-NEB，留出集 | E_KRA | Li/Na/K/Mg | 结构 | Δd_lin（全部）；作者筛选版 Δd（能匹配的路径） |
| UMA-disc | 作者 UMA-NEB，发现集 | 作者 KRA | Li/Na/K/Mg | 结构 | 作者在 NEB 过渡态上的 Δd（S1） |
| LiTraj | nebDFT2k | DFT 能垒 | Li | 材料 | 在 DFT-NEB 过渡态上的 Δd；BVSE-NEB |
| Lit | 文献 DFT-NEB（第 22 轮） | 文献 E_m | Li/Na/K/Mg | 成分 | 作者筛选版 Δd（能匹配的条目）；Δd_lin |

## 计算

- 每条路径在 v1.0 的网格上（2 个端点 + 7 个截面 × 81 个点）各算一次：
  - 静电能 E_el(x)，屏蔽长度 ρ 取 1.0、1.5、2.0、3.0 Å；
  - 空间挤压能 E_st(x)，参考距离用 d_eq。
- 其余所有组合都由这两项离线拼出。
- 一致性检查：用 ρ = 1.5、λ = 0.1、最小最大路径拼出的 ESB，必须与第 19、20、22 轮的 ESB 一致。

## 1. 各部分 × 路径

- 部分：
  - 完整 ESB（λ = 0.1）；
  - 只有静电（λ = 0）；
  - 只有空间挤压（λ = ∞）。
- 路径：
  - 优化（截面最小最大）；
  - 直线（每个截面只取直线上的点）。
- 指标：
  - 离子内 Spearman ρ 的加权平均，95% 整群 bootstrap 区间（1000 次，种子 61200）；
  - 宏平均 AUC-PR，阈值沿用：Li/Na/K 0.5 eV，Mg 1.5 eV。

## 2. 各种情况（子集）

- 所有数据集都分组：
  - 离子；
  - 化学类别：氧化物、硫化物（S/Se/Te）、卤化物、氮化物、混合阴离子、其他；
  - 跳跃长度：< 3 Å、3–4 Å、≥ 4 Å。
- 各数据集特有的分组：
  - UMA：端点能量差 |ΔE_end| < 0.05 eV（对称）对比 ≥ 0.05 eV（不对称）；
  - LiTraj：过渡态在中间图像，对比在端点图像；
  - Lit：GGA 对比其他泛函；含易变价过渡金属对比不含。
- 每个子集（n ≥ 30）报告完整 ESB、静电项、空间挤压项、直线路径版本和 Δd 基线的 ρ，以及 ESB − Δd 的 95% 区间。

## 3. 优化后

- 参数网格：
  - ρ ∈ {1.0, 1.5, 2.0, 3.0} Å；
  - λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, ∞}；
  - 路径 ∈ {优化, 直线}。
- 目标：离子内 ρ 的加权平均。
- 报告三种：
  1. **样本内最优**：在评估数据上直接选最优，只是上限，有过拟合。
  2. **公平估计**：
     - UMA：在开发集上选参数，在留出集上评估，与 v1.0 的选参方式相同；
     - LiTraj 和 Lit：5 折整群交叉验证，每折在其余 4 折上选参数，种子 61201。
  3. **跨数据集迁移**：在一个数据集上选出的参数，直接用到另外两个数据集上。
- 与冻结的 v1.0 对比。

## Results (2026-11-13)

- Grid energies: 3,179 UMA paths, 1,681 LiTraj hops and 424 literature entries; no errors.
- Checks against earlier rounds: LiTraj 1.000, literature 1.000, UMA vs the round-15 reference implementation 0.997.

**Parts × path** (pooled within-ion ρ; columns UMA-final / UMA-disc / LiTraj / Lit):

| Variant | UMA-final | UMA-disc | LiTraj | Lit |
|---|---|---|---|---|
| Full, optimised path (v1.0) | 0.754 | 0.719 | 0.617 | 0.419 |
| Full, straight path | 0.762 | 0.692 | 0.559 | 0.344 |
| Electrostatic only, optimised | 0.612 | 0.656 | 0.657 | 0.430 |
| Steric only, optimised | 0.737 | 0.682 | 0.589 | 0.353 |
| Δd baseline | Δd_lin 0.564 | NEB-TS Δd 0.639 | DFT-TS Δd 0.498 | screening Δd 0.185 |

- Path optimisation helps on 3 of 4 sets (+0.03 / +0.06 / +0.08); on UMA-final it is −0.01.

**Subgroups**:
- 48 subgroups with n ≥ 30. ESB − Δd is significantly positive in 23 and significantly negative in none.
- Largest gains:
  - LiTraj hops whose TS is at an end image: +0.41;
  - Lit Mg +0.56 and Li +0.23;
  - LiTraj halides +0.28.
- Weak spots:
  - sulfides on both DFT sets (ρ 0.18 and 0.13);
  - Lit K (−0.08, n.s.);
  - UMA-disc short hops vs the NEB-TS Δd (−0.17, n.s.).

**Optimisation**:
- UMA: tuning on dev with the finer grid gives 0.747 on final vs v1.0 0.754, so there is no gain. In-sample best on final is 0.767.
- LiTraj: 5-fold CV tuning gives 0.641 vs v1.0 0.615 on the same folds. The chosen parameters are electrostatic only or nearly so (in-sample best 0.657).
- Lit: CV gives 0.394 vs v1.0 0.359 on the same folds; electrostatic only is chosen (in-sample best 0.486).
- Transfer: weights tuned on a DFT set lose 0.13–0.14 on UMA, and UMA-tuned weights lose on both DFT sets. Mean over the three evaluation sets:
  - v1.0 0.597;
  - UMA-tuned 0.578;
  - LiTraj-tuned 0.566;
  - Lit-tuned 0.590.
- Post hoc landscape: ρ = 1.5 Å with λ = 0.03 beats v1.0 on all three sets (0.761 / 0.639 / 0.450). It was chosen on the test data, so it is only a candidate for a future spec (v1.1) that needs new independent data.
