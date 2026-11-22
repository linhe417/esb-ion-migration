# 第 11 轮预先登记：项目描述符在模拟迁移能垒上有没有信息

2026-11-12，写于计算任何描述符或统计量之前。用户批准（"1先做"）。

## 问题

第 1–10 轮在实验电导率上没有确认任何结构因子。可能有两种原因：
- 描述符本身不含迁移能垒的信息；
- 实验标签和样本量把信号淹没了。

本轮换成没有测量噪声的计算目标，即 Saravanan & Mo（Adv. Mater. 2026）用 UMA CI-NEB 计算的 Li 迁移能垒，检验同一批描述符，并与它们在实验数据上的表现对照。

## 数据

- 能垒：补充材料 S1 的 Li 表（`data/external/saravanan2026_si/adma75410-sup-0002-s1.xlsx`），共 1216 条路径、176 个 ICSD 结构，取作者给出的 `Ea_KRA`（eV）。
- 结构：figshare 10.6084/m9.figshare.32221506 的 NEB 图像（`data/external/uma_neb_figshare/`）。176 个结构与 S1 一一对应。
- 作者的结构 Δd：补充材料 S3 的 `Li_all` 表，按 ICSD 编号匹配。
- 不使用 S4：S4 的 228 个结构层面能垒中，只有 37 个在公开 NEB 数据里有结构。
- 已知情况：在锂路径上，我按"最高点减两端平均"自算的能垒，有 79 个结构与 S1 不一致，自算值最大到 28 eV，而 S1 最大 2.99 eV。所以只用作者的值。

## 结构重建

- 每个结构取路径编号最小的那条路径。第一个图像是含一个 Li 空位的弛豫超胞；把迁移的 Li 在最后一个图像中的位置（即原来的空位）补回去，得到完整超胞。迁移的 Li 定义为 Li 原子中首尾位移最大的那个。
- 检查：重建后的约化组成必须等于 S1 的组成，否则排除并记录。
- 局限：空位周围的弛豫保留在结构里，属于小的局部扰动。所有描述符都与超胞大小无关（第 6 轮已测试）。

## 目标

- 主目标 `E_min`：该结构所有已计算路径中 `Ea_KRA` 的最小值，即"最容易的一跳"。
- 次目标 `E_med`：路径 `Ea_KRA` 的中位数，只作描述。
- 局限：`E_min` 不是渗流能垒。最容易的一跳不一定能连成长程网络。

## 描述符（结构层面，共 13 个）

- 作者的描述符，作为参照：
  - S3 结构 Δd 3D：7 Å 内不渗流的取该列最大值，与第 10 轮规则相同；
  - S1 路径 Δd 的结构最小值。用哪一列由 T0 决定。
- 项目第 5 轮（`periodic_topology_round5.geometry_features`）：
  - r_3D_A、Li_framework_clearance_mean_A、volume_per_atom_A3、Li_density_A3_inv；
  - 网格点数按每轴 max(24, ⌈L/0.4 Å⌉)，L 为约化晶胞最长边，使分辨率接近第 5 轮的单胞网格。
- 项目第 6 轮（`paper_factors_round6.paper_features`，参数不变）：
  - Li_q6_mean、Li_q6_std、Li_first_shell_distortion、Li_CN_mean、Li_X_first_shell_mean_A、Li_environment_entropy、Li_hop_graph_entropy_rate。

## 检验

**T0 数据读取核对（不计入判定）**
- 在 1216 条路径上，计算 S1 中 `dd(TS_d),all` 和 `distance_deviation-TS` 两列与 `Ea_KRA` 的 Spearman ρ，以及宏平均 AUC-PR（低能垒定义为 Ea_KRA < 0.5 eV）。
- 论文报告 Li 上 Δd 的 AUC-PR 约为 80。哪一列接近 80，就作为"作者路径 Δd"。如果两列都不接近，记录下来，并两列都报告。

**T1 单独排序（主判定）**
- 对每个描述符，计算 Spearman ρ(描述符, E_min)，以及宏平均 AUC-PR（低能垒 = E_min < 0.5 eV；方向按物理预期取符号，同时报告原始 ρ）。
- 分组：化学体系，即元素集合。组 bootstrap 5000 次，种子 61110。
- 多重比较：13 个描述符，Bonferroni 区间为 1 − 0.05/13。
- 判定："在计算能垒上有信息" = Bonferroni 区间不含 0。

**T2 相对组成的增量**
- 设置：按化学体系分组的五折交叉验证，3 个种子，RF/Ridge/XGBoost，沿用 `round9_checks.run/gains`。
- 对照模型：元素分数 + 化学类别（`common.chemistry`）。
- 4 种加法：
  - +第 5 轮几何量（4 个）；
  - +第 6 轮标量（7 个）；
  - +作者 Δd（2 个）；
  - +全部 13 个。
- 指标：组等权 MAE（eV）的改善，组 bootstrap，Bonferroni 加宽，ncomp = 4 × 3 = 12。
- 判定：至少 2 个模型的加宽下限 > 0。

**T3 与实验数据对照（描述性）**
- 对 11 个项目描述符，把 T1 的 ρ(描述符, E_min)，与 ρ(描述符, 实验 log σ) 放在一起比较。
- 实验数据用 `experiments/paper_factors_round7_clean/cohort_features.csv` 的 210 条记录，用同样的组 bootstrap。
- 比较方向：能垒高对应电导率低，所以拿 ρ(描述符, E_min) 与 −ρ(描述符, log σ) 比。

**解释规则（预先写定）**
- 在计算能垒上通过、在实验上不通过：符合"实验标签或样本量是瓶颈"。
- 两边都不通过：说明描述符本身缺少迁移能垒的信息。
- 作者 Δd 是参照。项目描述符不如它，是预期之内的结果，不算失败。

**附带（描述性）**
用 S6 的 DFT-NEB 对 UMA-NEB 的比较，报告 UMA 能垒相对 DFT 的误差（MAE 和 Spearman），说明这个"干净目标"本身的精度。

## 解释边界

- 176 个结构是作者挑选的，不是随机样本。
- 计算能垒是 0 K 下理想晶格中的单跳能垒，不含载流子浓度、协同迁移和晶界。
- 结论只说明描述符是否包含迁移能垒的信息，不能说明能否预测实验电导率。
- UMA 本身相对 DFT 有误差。

## 补充（同日，仍在计算之前）：AUC-PR 的方向

"低能垒得分"的符号：+1 表示描述符越大、能垒越低；−1 表示越大、能垒越高。

| 符号 | 描述符 | 依据 |
|---|---|---|
| −1 | 两个 Δd | 收缩越多，能垒越高 |
| +1 | r_3D_A | 通道越宽，能垒越低 |
| +1 | Li_framework_clearance_mean_A | 离骨架越远，能垒越低 |
| +1 | volume_per_atom_A3 | 骨架越开放，能垒越低 |
| +1 | Li_density_A3_inv | Li 越密，跳跃距离越短 |
| −1 | Li_q6_mean | softness 论文：q6 越高越不易动 |
| +1 | Li_q6_std | 环境差异越大，越可能有低能垒位点 |
| +1 | Li_first_shell_distortion | 配位越畸变，Li 越"受挫" |
| −1 | Li_CN_mean | 低配位（四面体）位点通常能垒更低 |
| +1 | Li_X_first_shell_mean_A | Li–X 键越长，结合越弱 |
| +1 | Li_environment_entropy | 路径熵论文：环境越多样越易导 |
| +1 | Li_hop_graph_entropy_rate | 同上 |

T1 的判定只看 ρ 的双侧区间，不受这些符号影响。符号只用于 AUC-PR，属于描述性信息。

## Results (2026-11-12, see reports/round11_uma_neb_descriptors.md)

- T0: author path Δd `dd(TS_d),all` reaches path-level macro AUC-PR 79.2 (paper ≈ 80), so it is the column used.
- T1 (pre-registered, E_min): 7/13 pass. Path-min Δd ρ = 0.65; structural Δd 0.35. Project descriptors: Li density −0.32, environment entropy −0.31, hop entropy rate −0.31, Li–X distance −0.26, first-shell distortion −0.24.
- Post-hoc sensitivity (not pre-registered): n_paths correlates with E_min at ρ = −0.49, and with Li density / entropies at 0.43–0.54. After partialling out n_paths, only path-min Δd (0.53), Li–X distance (−0.36) and Li–framework clearance (−0.29) pass. E_med, which is unaffected by n_paths, agrees: clearance −0.41, Li–X −0.44.
- T2: author Δd passes in 3/3 models (+0.09 to +0.12 eV over control MAE 0.36–0.44). The round-5 set (−0.02 to +0.003) and the round-6 set (+0.01 to +0.03) fail. All 13 together pass, driven by Δd.
- S6: UMA vs DFT MAE 0.079 eV (182 paths); Li 0.073 eV (54 paths).
