# 第 43 轮：势垒还是指前因子？实验电导率差异的来源，以及 ESB 是否追踪实测活化能（事先登记，2026-11-16，写于计算之前）

## 数据
- experiments/paper_factors_round7_clean/cohort_features.csv（USMNet，210 条）：log σ（log_target）、实测活化能 Ea（Arrhenius Barrier (eV)，178 条有值）、
  测量温度（°C）、家族编号 leakage_group_id。
- ESB（v1.0 ESB_3D）、BVSE（bvse_formal E_3D）、Li–Li 冲突标记取自 USMNet 163 条（与第 42 轮相同）。
- 说明：log σ 在前几轮看过；Ea 列可能在第 1–8 轮的因子挖掘中看过，但从来没有和 ESB/BVSE 一起分析过。

## Q1：实验 log σ 的差异中，Ea 占多少（不用 ESB）
- x_E = −Ea/(k_B T ln10)，T 为测量温度（K）；log A′ = log σ − x_E（指前因子项，含 1/T 等常数）。
- 分解：var(log σ) = var(x_E) + var(log A′) + 2 cov(x_E, log A′)，三项都报告占 var(log σ) 的比例。
- R²_E = log σ 与 Ea 的 Pearson 相关的平方：
  - 跨家族：全部记录；
  - 家族内：先在每个家族（≥ 2 条记录）内减去均值再计算。
- 判定：R²_E ≥ 0.6 → "势垒主导"；0.3–0.6 → "混合"；< 0.3 → "指前因子主导"。跨家族、家族内分别判定。
- Meyer–Neldel：log A′ 对 Ea 的斜率 b，以及 T_MN = 1/(k_B ln10 · b)。
- 区间：按家族整群自助，2,000 次，种子 65430。

## Q2：ESB 追踪的是实测活化能，还是电导率
- 在 USMNet 163 条中同时有 ESB 和 Ea 的记录上计算：ρ(ESB, Ea) 和 ρ(−ESB, log σ)；BVSE 同样计算。
- 分层：全部、无冲突（最小 Li–Li ≥ 2.0 Å）、有冲突。
- **判定 "ESB 是实验势垒描述符"**：在**无冲突**子集上同时满足
  1. ρ(ESB, Ea) ≥ 0.30；
  2. 整群自助（同上）95% 下界 > 0；
  3. ρ(ESB, Ea) > ρ(BVSE, Ea)（点估计）。
  不满足 → 不支持，这条不再调参数重试。
- 次要（只报告）：
  - 在无冲突子集上，ρ(ESB, log A′)；
  - 控制 Ea 之后 ESB 与 log σ 的偏 Spearman。

## 补充登记 Q1-R：在 Laskowski 汇编上复现 Q1（2026-11-16，写于 Q1 结果之后、Q1-R 计算之前）
- 数据：data/processed/unified/measurement_records.csv 中 dataset = laskowski、activation_energy_eV 非空、sigma_relation 为 '='、
  log10_sigma_S_cm 非空的记录（约 850 条，均为文献报告的室温值）。T 取 298.15 K。保留 0 < Ea < 2.0 eV。
- 与 USMNet 的材料可能重叠，因此只算"部分独立"的复现。
- 计算与 Q1 完全相同：方差分解、Meyer–Neldel 斜率与 T_MN、跨家族和家族内 R²_E（家族 = leakage_group_id），整群自助 2,000 次，种子 65430。
- 判定同 Q1 的三档。"复现成功" = 跨家族的档位与 Q1 相同，并且家族内 R²_E < 0.6。

## 结果（2026-11-16）
### Q1（USMNet，178 条，77 个家族）
- 方差比例：var(x_E) 1.53，var(log A′) 1.09，2cov −1.62，说明活化能和指前因子强烈互相抵消（Meyer–Neldel 补偿）。
- MN 斜率 8.9 /eV [6.3, 11.7]，T_MN ≈ 564 K。
- R²_E：跨家族 0.34 [0.17, 0.52] → "混合"；家族内 0.21 [0.04, 0.87] → "指前因子主导"（区间很宽）。
### Q1-R（Laskowski，812 条，169 个家族）——**没有复现**
- R²_E：跨家族 0.71 [0.62, 0.78] → "势垒主导"；家族内 0.63 [0.53, 0.75] → "势垒主导"。Spearman(Ea, log σ) = −0.77。
- MN 斜率 4.6 /eV [3.3, 5.9]，T_MN ≈ 1100 K，与 USMNet 不一致。
- 可能原因（未检验）：Laskowski 的室温值有一部分是用拟合的 Ea 从高温外推得到，会人为增强 Ea 与 σ 的相关；两套数据的材料组成也不同。
- 结论：**"势垒只解释一小部分电导率差异"不能作为一般结论**，结果取决于数据集。
### Q2（ESB 是否追踪实测 Ea）——**不支持**
- 无冲突子集（77 条）：ρ(ESB, Ea) = 0.15 [−0.15, 0.38]，BVSE 0.31，ρ(−ESB, log σ) = 0.22。三条判定都不满足。
- 全部 130 条：ρ(ESB, Ea) = 0.24，ρ(−ESB, log σ) = 0.50。ESB 与 σ 的相关大部分不是通过 Ea 实现的，与第 42 轮的冲突混杂一致。
- 控制 Ea 后，偏 ρ(−ESB, log σ | Ea) = 0.16（无冲突子集）。
- 按规则，"ESB 是实验势垒描述符"不成立，不再调参数重试。
