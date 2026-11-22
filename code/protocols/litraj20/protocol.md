# 第 20 轮预先登记：LiTraj nebDFT2k 独立 DFT 检验（ESB v1.0）

2026-11-12，用户批准（"做"）。写于计算任何描述符之前。只看过：索引表的列名、跳跃数、材料数和划分标签。

## 数据

- LiTraj nebDFT2k（Dembitskiy 等，npj Comput. Mater. 2025；MIT 许可）：1,681 条 Li 空位跳跃。
- 文件 nebDFT2k.zip 的 SHA-256 为 b7a99d89…207d7f。
- 目标：`em_dft`，即作者给出的 DFT(PBE) CI-NEB 迁移能垒。
- 这批数据与 Saravanan 的 UMA 数据集、我们的开发过程**完全独立**。ESB 的参数按规格书 v1.0 冻结，不做任何调整。

## 描述符

- **ESB（v1.0，不需要 NEB，也不需要 DFT）**：
  - 只用 `*_init.xyz`（DFT 弛豫之前的 BVSE-NEB 初始路径）的第一帧和最后一帧；
  - 迁移原子 = Li 中首尾位移最大者；骨架 = 第一帧去掉迁移原子；
  - 电荷由完整组成（超胞加回一个 Li）的形式氧化态给出；
  - 其余设定按规格书。
- **Δd@ESB-TS** 与**结合版**（ESB 与 Δd@ESB-TS 的秩平均）：按规格书，同样只用 init 结构。
- **Δd_NEB（按作者论文的定义）**：
  - 迁移离子放在 DFT-NEB（`*_relaxed.xyz`）能量最高图像中的位置；
  - 其余原子用 init 第一帧的未弛豫位置；
  - 参考距离 = 两端位点（init 首帧和末帧）在 S5 Li 截断内同元素邻居的平均距离。
  - 这是对作者定义的最佳近似。我们的实现与作者 S1 的相关只有约 0.5–0.7，会作为局限写明。
- **BVSE-NEB 能垒**：索引表中的 `em_bvse`，由 LiTraj 作者计算，作为 BVSE 对照。
- **跳跃距离**。
- 消融（描述性）：只用空间挤压、只用静电。

## 检验（按材料 bootstrap 5000 次，种子 61160；低能垒阈值 0.5 eV）

- **主判定 H1（用户的核心问题）**：完全不需要 NEB 的**结合版**，是否稳定超过需要 NEB 的 Δd_NEB？标准：ρ(结合版) − ρ(Δd_NEB) 的 95% 区间 > 0。
- **H2**：ESB 单独 − Δd_NEB 的 ρ 差值区间 > 0。
- **H3**：ESB 单独 − BVSE-NEB 能垒的 ρ 差值区间 > 0。
- 描述性：宏平均 AUC-PR；按阴离子化学分组；按 LiTraj 自带的 train/val/test 划分分别报告。
- 结果无论正负都如实报告；本数据只计算一次，之后不调参。

## Results (2026-11-12, single run)

1,681 hops / 867 materials, 0 errors. 215 hops have the DFT-NEB energy maximum at an endpoint image. Median ESB-TS error vs the DFT TS is 0.53 Å.

| Descriptor | ρ with em_dft [95%] | AUC |
|---|---|---|
| ESB (NEB-free) | 0.617 [0.573, 0.658] | 76.5 |
| combo (NEB-free) | 0.608 [0.562, 0.649] | 76.1 |
| Δd@ESB-TS | 0.528 | 71.9 |
| Δd at DFT-NEB TS | 0.498 [0.445, 0.548] | 70.3 |
| BVSE-NEB barrier | 0.665 [0.621, 0.704] | 79.5 |
| hop length | 0.550 | 73.6 |
| ablation: electrostatic only | 0.657 | 78.4 |
| ablation: steric only | 0.589 | 75.3 |

- **H1 PASSED:** combo − Δd_NEB = +0.110 [0.075, 0.147].
- **H2 PASSED:** ESB − Δd_NEB = +0.119 [0.070, 0.169].
- **H3 FAILED:** ESB − BVSE-NEB = −0.047 [−0.080, −0.014].
- Subgroups, ESB vs Δd_NEB: oxides 0.63 vs 0.51 (n = 1443); halides 0.56 vs 0.28; nitrides 0.70 vs 0.68; sulfides 0.18 vs 0.14 (all weak, n = 83).
- Implementation check (post hoc): on the UMA discovery subset, our NEB-TS Δd vs the authors' S1 values, ρ with barrier: K 0.651 vs 0.644, Li 0.686 vs 0.703, Mg 0.484 vs 0.426, Na 0.482 vs 0.606 (mean −0.02). The Li handicap is −0.017, well below the H2 margin.
- Caveats:
  - LiTraj DFT-NEB paths were initialised from BVSE-NEB, which may favour BVSE.
  - BVSE-NEB still needs an (empirical) NEB.
  - On LiTraj the electrostatic part dominates (opposite of the UMA ablation).
