# 第 15 轮预先登记：代理能垒 C2，目标是明显强于 Δd

2026-11-12，用户批准（"做 C2"）。写于计算任何 C2 数值之前。

## 构造

- 输入：骨架固定为 NEB 初态 F0，即弛豫过的含空位超胞，去掉迁移原子 k。初态位置 x₀，终态位置 x₁（最小镜像）。不使用 NEB 的任何中间图像或能量。
- 能量函数，两个参数 ρ 和 λ：

  E(x) = q_m · Σ_{j ≠ k, 阳离子} q_j · erfc(r_j/ρ)/r_j + λ · Σ_{j ≠ k} max(0, r_ref,j − r_j)²

  - 第一项：屏蔽库仑排斥。阳离子包括其他迁移离子；q 为形式氧化态（第 14 轮的 oxidation.json）；q_m 为迁移离子的电荷。
  - 第二项：空间挤压，对截断半径内的所有原子求和。
  - r_ref 有两种候选：
    - "deq"：仿 Δd，取该元素邻居在两端的平均距离，截断用 S5；没有参考距离的元素不计入挤压项；
    - "radii"：迁移离子与邻居的离子半径之和（Shannon；阴离子半径同第 13 轮；阳离子用 average_ionic_radius）。
- 路径搜索（不需要 NEB 的最小最大近似）：
  - 把 x₀→x₁ 的直线等分为 11 个截面（不含两端）；
  - 每个截面上，在垂直于跳跃方向的平面内搜索位移：半径 0–1.5 Å，步长 0.1 Å；方位角 30° 一格；
  - 取每个截面上 E 的最小值。
- C2 = max_截面 min_平面 E − [E(x₀) + E(x₁)]/2，即 KRA 形式。
- 参数网格：ρ ∈ {1.5, 2, 3} Å；r_ref ∈ {deq, radii}；λ ∈ {0, 0.1, 0.3, 1, 3, 10, 30, ∞}，其中 ∞ 表示只用挤压项。
- 在开发集上选出四种离子平均 Spearman ρ 最高的组合，冻结后不再改动。

## 数据划分

- 路径：第 14 轮的 3179 条，目标为我们自己的 E_KRA。
- **开发集**：第 13 轮 E1 的发现集，加上第 14 轮确认集中按结构随机抽取的 50%（每种离子分别抽，numpy 种子 61120）。
- **最终测试集**：第 14 轮确认集中剩下的 50% 结构，只在参数冻结后计算一次。
- 说明：最终测试集的结构在第 14 轮评估 Ec_lin 时出现过，但 C2 从未在上面计算过。

## 对照基准

- Δd_free：作者实际用于筛选的不需要 NEB 的 Δd，来自 14b 的 dd_fast 路径对应。
- Δd_lin、Ec_lin（第 14 轮）。
- 作者需要 NEB 的 Δd 只在发现集上有，属于开发集，只作描述。

## 判定（最终测试集，分离子）

- 单个描述符，不拟合任何模型：
  - 宏平均 AUC-PR，低能垒阈值 Li/Na/K 0.5 eV、Mg 1.5 eV；
  - Spearman ρ，以及与 Δd_free 的差值，按结构 bootstrap 2000 次，种子 61121。
- **"明显强于 Δd"** = 在至少 3/4 种离子上同时满足：
  - AUC(C2) − AUC(Δd_free) ≥ 5；
  - ρ 差值的 95% 区间 > 0。
- 次要（描述性）：C2 对比 Ec_lin；留一离子检验（在三种离子的开发集上选参数，在第四种离子的最终测试集上评估）。

## 解释边界

- 能垒来自 UMA；383 个结构是作者挑选的。
- 截面独立求最小值，是对最小能量路径的近似。
- 形式电荷和固定的屏蔽长度都是简化处理。

## Results (2026-11-12)

- Frozen on dev: ρ = 1.5 Å, r_ref = deq, λ = 0.1. Dev mean Spearman 0.756 (K 0.85, Li 0.77, Mg 0.66, Na 0.74). LOIO choices are near-identical combos.
- **Pre-registered test PASSED in 4/4 ions** (final split, paths with a dd_free match). AUC C2 vs Δd_free: Li 74.8 vs 59.2, Na 69.6 vs 57.3, K 74.8 vs 62.9, Mg 80.5 vs 59.7. ρ diff CIs all > 0.
- **Baseline caveat (found while running 14b):** the per-path dd_fast (authors' screening) Δd is weak.
  - ρ with E_KRA is 0.06–0.55; ρ with the authors' NEB-TS Δd is 0.18–0.59.
  - 25% of NEB paths are unmatched, mostly because each path's own vacancy relaxation moves its endpoints > 0.3 Å from the reconstructed pristine sites.
  - Passing against this baseline is therefore not "clearly stronger than Δd".
- Stricter comparisons (post hoc, not pre-registered):
  - Final split, all paths, C2 vs our NEB-free dd_lin:
    - ρ: K 0.73 vs 0.56, Li 0.75 vs 0.63, Mg 0.78 vs 0.59, Na 0.79 vs 0.45 (diff CIs > 0 for K and Li);
    - AUC: K 81.3 vs 74.4, Li 80.0 vs 73.3, Mg 86.0 vs 75.6, Na 84.1 vs 70.8 (diff CIs > 0 for Li and Mg).
  - Discovery subset (part of dev, so descriptive), C2 (NEB-free) vs the authors' NEB-TS Δd:
    - ρ: K 0.83 vs 0.64 (CI > 0), Li 0.75 vs 0.70, Mg 0.50 vs 0.43, Na 0.60 vs 0.61;
    - AUC: K 89.0 vs 80.5, Li 76.3 vs 76.8, Mg 78.4 vs 80.5, Na 78.1 vs 81.2.
  - Hop length is a strong baseline on the final split (AUC 79.7–84.3). C2 still adds beyond hop in both sets (partial 0.33–0.68, all CIs > 0). CV AUC hop + C2 vs hop: final +2.9 to +6.4; discovery +2.2 to +40.
  - S6 DFT check: only 12 paths map onto the NEB zip, too few to conclude. UMA vs DFT ρ = 0.98 on them.
