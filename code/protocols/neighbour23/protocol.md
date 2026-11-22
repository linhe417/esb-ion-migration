# 第 23 轮预先登记：ESB 胜过 Δd 的信息是否几乎全部来自第二近邻

2026-11-13，用户提出假设并要求加入论文（"Δd 确实丢掉了其他邻居的信息，但关键几乎全部来自第二个邻居。加上这个实验"）。写于计算之前。ESB 其余部分按规格书 v1.0，不调参。

## 假设

Δd 对每种元素只看最近的一个原子。ESB 的空间位阻项对所有邻居的挤压平方求和。
假设 H：ESB 相对"只看最近邻"所多出的信息，几乎全部来自每种元素的**第二近邻**。

## 构造（近邻截断阶梯）

在 ESB 路径网格的每个点上，空间位阻项对每种元素 e 只保留挤压最大的 k 个原子，也就是距离最近的 k 个：

E_s,k(x) = Σ_e Σ_{该元素最近的 k 个原子} max(0, d_eq,e − r)²

- k 取 1、2、3、4、6 和全部。"全部"就是 ESB v1.0。
- 两组阶梯：
  - **只有空间位阻项**：主分析，因为 Δd 本身不含静电；
  - **完整 ESB**：静电项不变，加上 λ = 0.1 乘以 E_s,k；次要分析。
- 描述性变体：
  - 每种元素只用第二近邻（"仅第 2 近邻"）；
  - 不分元素、取整体最近的 k 个原子（k = 1、2、全部）。
- 路径与 v1.0 相同：7 个截面 × 81 个点，取截面最大、截面内最小。

## 数据

- **UMA-NEB 最终测试集**（作者数据，按结构划分的留出集）：Li、Na、K、Mg 四种离子，目标为 E_KRA。主数据之一。
- **LiTraj nebDFT2k**（1,681 条 Li 跳跃，DFT）：主数据之一。
- UMA 发现集（作者能垒）：只作描述。

## 指标与判定

- 指标是离子内 Spearman ρ。
- 差距回收比例 R₂ = (ρ_k=2 − ρ_k=1) / (ρ_全部 − ρ_k=1)，只在 ρ_全部 − ρ_k=1 ≥ 0.02 时计算，否则记为"无差距"。
- **H 成立**须同时满足以下三条（只有空间位阻项的阶梯）：
  - UMA 最终测试集上四种离子的平均 R₂ ≥ 0.8；
  - LiTraj 上 R₂ ≥ 0.8；
  - UMA 上有差距的离子中，至少 3/4 的 R₂ ≥ 0.8。
- 若平均 R₂ 在 0.5–0.8 之间，判为"部分支持"；< 0.5 判为"不支持"。
- 补充检验：ρ_全部 − ρ_k=2 的 95% 区间。按结构（UMA）或材料（LiTraj）bootstrap 2000 次，种子 61180。区间包含 0，说明 k = 2 与全部邻居的差别在统计上分不出来。
- 完整 ESB 阶梯、发现集和描述性变体都只作描述，不参与判定。

## Results (2026-11-13)

- Checks: the k = all ladder reproduces round 19 (UMA, Spearman 1.000) and round 20 (LiTraj, 1.000). No errors.
- **Verdict H: partially supported.**
  - UMA final mean R₂ = 0.93 (≥ 0.8) and LiTraj R₂ = 1.18 (≥ 0.8).
  - Among the UMA ions with a gap ≥ 0.02, only 2 of 3 reach R₂ ≥ 0.8: K 0.83, Li 2.67 (k = 2 beats all), Mg 0.55. Na has no gap (k = 1 0.783 vs all 0.772).
- ρ_all − ρ_k=2 has a 95% interval containing 0 in every set: K [−0.02, 0.04]; Li [−0.07, 0.01]; Mg [−0.00, 0.11]; Na [−0.02, 0.01]; LiTraj [−0.02, 0.01].
- **Key descriptive finding: most of ESB's advantage over Δd is already present at k = 1** (nearest atom of each element only).
  - UMA final, mean ρ over ions: Δd_lin 0.558 → steric k=1 0.707 → k=2 0.746 → all 0.749. Of the gain over Δd_lin, about 78% is present at k = 1, about 21% comes from the 2nd neighbour, and about 1% from neighbours beyond the 2nd.
  - LiTraj: Δd at the DFT-NEB TS 0.498 → k=1 0.569 → k=2 0.593 → all 0.589.
  - The extra neighbours matter only for K (+0.07) and Mg (+0.09). For Li and Na, truncating at k = 2–3 is as good as or better than all neighbours.
- Interpretation: the hypothesis "Δd discards information from other neighbours, and that information comes mostly from the 2nd neighbour" holds for the additional-neighbour part. The main gain, however, comes from how the nearest neighbours are treated: summing squared overlaps over elements instead of taking the maximum over elements, the minimax path, and subtracting the end-site energies. Splitting these three effects is a follow-up, not yet done.
