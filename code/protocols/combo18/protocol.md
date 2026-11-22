# 第 18 轮预先登记：在 ESB 预测的过渡态上计算 Δd，以及 ESB + Δd 的结合

2026-11-12，用户批准（"开始做 只用快速代码"）。写于计算之前。只用几何计算，不用 MLIP、NEB 或 DFT。

## 构造

- **ESB 过渡态位置**：沿用 17b 的定义，即 ESB 最高截面上的能量最低点。骨架为 NEB 初态（去掉迁移原子）。
- **Δd@ESB-TS**：在该点计算 Δd = max_j (d_ref,j − d_j)，其中 d_j 是到元素 j 的最近距离。参考距离 d_ref 有两种：
  - "mean"：两端位点在 S5 截断内同元素邻居的平均距离，即作者的定义；
  - "nn"：两端位点的最近距离，与 Δd_lin 相同。
  - 在发现集上选与作者 S1 的 Δd（需要 NEB 的版本）Pearson 相关更高的一种，冻结。
- **结合版**：ESB 与 Δd@ESB-TS 的秩平均（各自换算成离子内的排名后取平均），不拟合任何参数。

## 数据与划分

- 沿用第 15 轮的划分：开发集用于选参考距离的定义；最终测试集只计算一次。
- 对比对象：
  - 作者用于筛选的 Δd（dd_fast，只在能对上的路径上有）；
  - Δd_lin；
  - ESB 单独；
  - 作者需要 NEB 的 Δd（只在发现集上有，属于开发集，只作描述）。

## 判定（最终测试集，Spearman ρ 差值，按结构 bootstrap 2000 次，种子 61150）

- **P1**：Δd@ESB-TS 胜过作者的筛选版 Δd，即 ρ 差值的 95% 区间 > 0，在 ≥ 3/4 种离子上成立。
- **P2**：结合版胜过 ESB 单独，即 ρ 差值的 95% 区间 > 0，在 ≥ 3/4 种离子上成立。
- 描述性：AUC-PR；在发现集上，结合版对比作者需要 NEB 的 Δd。

## Results (2026-11-12)

- Reference definition frozen on discovery: "mean" (Pearson vs S1 Δd 0.585 vs 0.506 for nn; Δd_lin 0.469).
- **P1 FAILED (1/4).** Δd@ESB-TS vs the authors' screening Δd, ρ:
  - Li 0.74 vs 0.30, CI [0.29, 0.56];
  - K 0.53 vs 0.37 [−0.04, 0.40]; Mg 0.65 vs 0.27 [−0.01, 0.67]; Na 0.39 vs 0.38.
- **P2 FAILED (0/4).** Combo vs ESB alone: diff −0.07 to +0.03 (ESB ρ 0.73–0.79, combo 0.68–0.79).
- Discovery (descriptive, dev data), ρ vs the authors' NEB-TS Δd:
  - Δd@ESB-TS: K 0.62 vs 0.64, Li 0.73 vs 0.70, Mg 0.51 vs 0.43, Na 0.56 vs 0.61;
  - combo (fully NEB-free): K 0.77 [diff CI 0.04, 0.24], Li 0.78 [0.03, 0.13], Mg 0.54, Na 0.62;
  - AUC combo vs NEB Δd: 86.2/77.7/82.2/80.3 vs 80.5/76.8/80.5/81.2.
