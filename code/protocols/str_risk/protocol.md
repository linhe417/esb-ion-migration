# STR 风险排查：预先登记

2026-11-12，用户批准（"开始"）。写于计算任何 STR 与能垒、通道扩张的关系之前。此前只做过 10 种材料的试点，没有读取任何标签。

## STR 的定义（本轮固定）

- 超胞：按 dd_fast 自己的规则（`_sc_reps`）先把晶胞扩成超胞，并确认 dd_fast 不会再扩。不扰动的基准与扰动后的计算都用这同一个超胞。
- 扰动：所有原子独立地加各向同性的高斯位移，均方根位移为 a（每个分量的标准差为 a/√3）。a 取 0.05、0.10、0.20 Å，每个幅度 3 个重复，随机种子由（结构名, a, 重复编号）的 CRC32 决定。
- STR_a = 3 个重复的 Δd_3D 平均值 − 不扰动时的 Δd_3D。**主定义为 STR_0.10。**
- 7 Å 内不渗流时，Δd_3D 取该列的最大值（与第 10 轮相同），并记录次数。
- 次要量：重复间的标准差；STR_0.05；STR_0.20。

## 风险 1：STR 是不是 Δd 的重复（主检验）

- 样本：第 11 轮的 176 个 Li 结构。完整结构由 NEB 初态加回空位重建，方法同第 11 轮。
- 主目标：E_med，即作者 S1 中该结构各路径 Ea_KRA 的中位数，不受路径数影响。
- 统计量：偏 Spearman ρ(STR_0.10, E_med | Δd_3D(0))，用秩残差法计算。按化学体系分组 bootstrap 5000 次，种子 61114。
- **过关**：95% 区间不含 0。
- 次要（描述性）：
  - ρ(STR, Δd_3D(0))；ρ(STR, E_med)；
  - 以 E_min 为目标、同时扣除 Δd_3D(0) 和 log(路径数) 的偏相关；
  - 我们的 Δd_3D(0) 与作者 S3 结构 Δd 的相关，作为实现核对。

## 风险 2：随机扰动有没有物理意义

- 用作者 S1 的 `perc_channel_expansion`，即真实 NEB 弛豫中邻居原子的最大位移，按结构取平均。
- 统计量：Spearman ρ(STR_0.10, 平均通道扩张)，分组 bootstrap 同上。
- **过关**：95% 区间不含 0，方向不限。
- 不过关时，STR 只能解释为纯几何的敏感度。

## 风险 3：扰动方式是否影响结果

- 用试点的 10 种材料，比较两种做法的 STR_0.10 排序：
  - 试点做法：先扰动晶胞，再扩成超胞；
  - 本轮做法：先扩成超胞，再扰动。
- **过关**：Spearman ρ > 0.8。

## 风险 4：新颖性

- 检索结构扰动或热无序对离子迁移网络渗流的影响，看是否已有相同做法。

## 解释边界

- 这只是风险排查，不是对 STR 的确认性检验。即使全部过关，也还需要在 1000 个结构上、用独立目标（扩散系数）再检验一次。

## Results (2026-11-12)

1800 runs, 0 errors, median 4.2 s per run.

- Implementation check: our unperturbed Δd_3D vs the authors' S3 structural Δd gives ρ = 0.90.
- **Risk 1 (primary) FAILED.** Partial ρ(STR_0.10, E_med | Δd_3D) = −0.10 [−0.26, 0.06].
  - Descriptive: STR_0.05 partial −0.04; STR_0.20 partial −0.20. With E_min (also partialling log n_paths) all are ≈ 0.
  - Between-structure SD of STR_0.10 is 0.039 Å vs replicate SD 0.017 Å.
  - Caveat: structural Δd_3D itself correlates only 0.12 with E_med, so E_med is a weak target for network-level descriptors.
- **Risk 2 FAILED.** ρ(STR_0.10, mean S1 channel expansion) = −0.08 [−0.24, 0.08]. Random isotropic perturbation sensitivity does not track the real NEB framework response. That real response (channel expansion) itself correlates 0.49 with E_med.
- **Risk 3 PASSED.** Supercell-level vs unit-cell-level perturbation STR_0.10: Spearman 0.96 over 10 materials.
- **Risk 4:** the phenomenon (random distortion changes percolation) is known: generic lattice percolation, BVSE studies, the high-entropy mechanism. No prior use as a barrier descriptor was found.
- Post hoc sensitivity (not pre-registered):
  - Excluding 22 structures non-percolating at baseline or under perturbation: STR_0.10 partial −0.08 [−0.26, 0.08].
  - STR_0.20 partial −0.19 [−0.35, −0.03] (all 176: [−0.33, −0.05]). This is a secondary amplitude, uncorrected for 3 amplitudes, so it counts as a weak lead only.
