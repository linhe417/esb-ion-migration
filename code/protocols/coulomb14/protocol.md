# 第 14 轮预先登记：Δd 之外的阳离子静电排斥（确认检验）

2026-11-12，用户批准（"直接开始"）。写于在确认集上计算任何描述符与能垒的关系之前。

## 背景

- 事后扫描 E2（第 13 轮）在"能垒一致的子集"上发现：S1 的 BVSE-cation-KRA 在扣除 Δd 后，四种离子的偏相关为 0.48–0.70。
- 本轮的任务：
  - 自己实现这个量；
  - 做一个不需要 NEB 的版本；
  - 在**没有参与发现的路径**上做确认。

## 数据划分

- 路径：第 13 轮阶段 0 的 3179 条可用路径。目标为由 NEB 图像能量算出的 E_KRA。
- 发现集：E1 中 S1 能垒与能量文件一致的 209 个结构，只用于核对实现和冻结参数。
- **确认集：其余所有结构**（各离子的剩余部分），目标同样用我们自己的 E_KRA。确认集只计算一次，不调参数。

## 描述符（全部由我们自己计算）

- 记号：q_j 为形式氧化态，由第 10 轮的精确快速氧化态猜测算出，按结构的完整组成计算。阳离子 = 非阴离子元素（阴离子 = O, S, Se, Te, F, Cl, Br, I, N）。
- 骨架位置：
  - F0 = 图像 0（初态）；F6 = 图像 6（终态）；
  - Fmid = F0 与 F6 的中点，即 NEB 弛豫之前的过渡态骨架。
- **Δd_TS（作者式，需要 NEB 的过渡态位置）**：
  - 参考距离：在初态（F0）和终态（F6）上，分别计算迁移离子到元素 j 的所有邻居的平均距离，再对两端取平均。邻居截断半径用 S5 表中该离子的 `1st_neigh_cutoff`。
  - 迁移离子放在 NEB 能量最高图像中的位置，骨架取 Fmid，计算到元素 j 的最近距离。
  - Δd = max_j (参考距离 − 最近距离)。
  - 核对：在发现集上与 S1 的 `dd(TS_d),all` 比较，Pearson ≥ 0.9 才视为实现一致；否则在结果中如实说明。
- **Δd_lin（不需要 NEB）**：骨架固定为 F0，迁移离子沿直线从初态移到终态，取 21 个等分点。参考距离同上（两端都在 F0 中计算），Δd_lin = max_s max_j (参考距离 − d_j(s))。
- **库仑排斥**：E(x, F) = Σ_j q_j · erfc(r_j/ρ) / r_j，对迁移离子以外的阳离子求和，距离按最小镜像。
  - KRA 形式：
    - 需要 NEB 的版本：Ec_TS = E(过渡态位置, Fmid) − [E(初态, F0) + E(终态, F6)]/2；
    - 不需要 NEB 的版本：Ec_lin = max_s E(x(s), F0) − [E(x(0), F0) + E(x(1), F0)]/2。
  - 参数冻结：在 ρ ∈ {1, 2, 3} Å 与"是否计入其他迁移离子"这 6 种组合中，选在发现集上与 S1 BVSE-cation-KRA 的 Pearson 最高的一种，之后固定不变。
- **拆分对照**（不需要 NEB 的版本，参数同上）：
  - 只加电荷：只计最近的一个阳离子，q_j / r_j；
  - 只累加：所有阳离子，电荷全部设为 1；
  - 完整：Ec_lin。

## 检验（只在确认集上，分离子）

- 统计量：
  - 偏 Spearman ρ(Ec, E_KRA | Δd)，用秩残差法计算，按结构 bootstrap 2000 次，种子 61116；
  - 按结构分组的五折交叉验证逻辑回归的宏平均 AUC-PR，比较"只用 Δd"和"Δd + Ec"。低能垒阈值：Li/Na/K 为 0.5 eV，Mg 为 1.5 eV。
- **主判定（不需要 NEB 的版本：Δd_lin 与 Ec_lin）**：在 4 种离子中至少 3 种上，同时满足：
  - 偏相关的 95% 区间 > 0；
  - AUC 提高 ≥ 2 个点。
- 次要判定：用需要 NEB 的版本（Δd_TS 与 Ec_TS），标准相同。
- 拆分对照只作描述：比较三种版本扣除 Δd_lin 后的偏相关。

## 解释边界

- 能垒来自 UMA，相对 DFT 有约 0.07–0.08 eV 的误差。
- 对不对称的跳跃，我们的 KRA 定义与 S1 不同。
- 形式氧化态和固定的屏蔽长度都是简化处理，不等同于 softBV 的完整 BVSE。
- 383 个结构是作者挑选的。

## Results (2026-11-12)

- Frozen variant: ρ = 2 Å, other mobile ions included. Pearson vs S1 BVSE-cation-KRA: Li 0.87, Na 0.83, Mg 0.53, K 0.52.
- **Δd implementation check FAILED the pre-registered 0.9.** Our Δd_TS vs S1 Pearson: Li 0.67, K 0.54, Na 0.48, Mg 0.46. "Beyond Δd" in the main test is therefore relative to our approximation of Δd.
- **Primary (NEB-free, confirmation set) PASSED in 4/4 ions.** Partial ρ(Ec_lin, E | Δd_lin) and grouped-CV AUC:

| Ion | Partial ρ [95%] | AUC Δd → Δd + Ec |
|---|---|---|
| Li | 0.62 [0.52, 0.70] | 74.3 → 80.6 |
| Na | 0.52 [0.28, 0.68] | 70.2 → 78.0 |
| K | 0.46 [0.33, 0.61] | 75.5 → 81.8 |
| Mg | 0.36 [0.31, 0.48] | 67.6 → 74.7 |

- Secondary (NEB-TS, confirmation set) PASSED in 4/4 ions. AUC gains +2.1 to +6.6.
- Ablations (confirmation, NEB-free), partial given Δd_lin:
  - count-only (all cations, unit charge): 0.32–0.60;
  - nearest cation with charge: 0.17–0.48;
  - full: 0.36–0.62, with the largest AUC gains.
- Post hoc checks (not pre-registered):
  - Hop length: Ec correlates with hop at 0.49–0.68. Partial given Δd_lin and hop stays positive (K 0.44, Li 0.50, Mg 0.17, Na 0.40; all CIs > 0). AUC gain over Δd + hop is K +3.9, Li +1.8, Mg −0.2, Na +1.4.
  - Ec_lin alone beats Δd_lin alone in AUC for Li (80.0 vs 74.3), Na (74.4 vs 70.2) and Mg (70.6 vs 67.6), but not K (74.6 vs 75.5).
  - Against the authors' own NEB-TS Δd (discovery subset, not independent), NEB-free Ec partial: K 0.48, Li 0.53, Mg 0.36, Na 0.44 (all CIs > 0). With hop also partialled out: 0.38–0.50. AUC gains are mixed: K +8.1, Li +4.2, Mg −4.0, Na −2.2.

## 14b 预先登记（2026-11-12，写于计算 dd_fast 之前）：对照作者真正不需要 NEB 的 Δd

- 作者用于筛选的 Δd 是弯曲路径优化版本。用逐位一致的移植版 dd_fast，在由 NEB 初态加回空位重建的完整超胞上计算每条跳跃的路径 Δd，记为 Δd_free。
- 路径对应：dd_fast 的跳跃对与 NEB 路径按"起点相同（最小镜像，容差 0.3 Å）且跳跃矢量相同（容差 0.3 Å，两个方向都试）"匹配。对不上的路径记录下来并排除。
- 检验沿用第 14 轮，只把 Δd_lin 换成 Δd_free：
  - 主检验：确认集，偏相关 ρ(Ec_lin, E_KRA | Δd_free) 的 95% 区间 > 0，且分组交叉验证 AUC 提高 ≥ 2，在 ≥ 3/4 种离子上成立；
  - 另外描述性地比较单独使用时 Δd_free 与 Ec_lin 的 Spearman ρ 和 AUC，差值按结构 bootstrap。
