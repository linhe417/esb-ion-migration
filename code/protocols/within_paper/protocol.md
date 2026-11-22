# 第 12 轮预先登记：同一篇论文内部的成分系列

2026-11-12，用户批准（"同一篇论文内的成分系列 做一下"）。写于计算任何变量与电导率的关系之前。此前只统计过：至少 3 个成分的论文有 103 篇，论文内电导率跨度中位数 1.33 dex，组内方差约占总方差的四分之一。

## 问题

第 1–11 轮的跨论文比较里，标签噪声和家族差异淹没了信号。本轮只比较同一篇论文内部的成分差异。同一实验室、同一合成和测量流程下，这些干扰大部分可以抵消。

要回答的问题：有文献依据的成分层面假设，在论文内部能否得到一致的支持？

## 数据与单元

- 来源：`data/processed/unified/reported_rt_candidates.csv`，共 1393 条室温记录，包含 OBELiX、LiIon、McHaffie。
- 单元：（DOI, composition_key）。同一单元的多条记录取 log σ 的中位数。这类记录通常是不同库对同一个数的转录，或同一成分的不同工艺。
- 系列：同一 DOI 下至少 3 个不同成分。所有成分须属于同一化学类别（`common.chemistry`），跨类别的论文排除，因为它们更像综述性的比较，不是成分系列。
- 每个假设只用该变量在论文内至少取 3 个不同值的论文。

## 假设与变量（全部只由组成计算，H4 例外）

阴离子 = O, S, Se, Te, F, Cl, Br, I, N；其余非 Li 元素都算"骨架阳离子"（包括 P、B、Si）。

| 编号 | 变量 | 预期方向（与 log σ） | 依据 |
|---|---|---|---|
| H1 | Li 原子分数 | 双侧检验；另报二次项（是否有最优值） | 载流子浓度；石榴石等存在最优 Li 含量 |
| H2a | 骨架阳离子构型熵 −Σ xᵢ ln xᵢ（只在骨架阳离子之间归一化） | + | Zeng 2022 高熵机理 |
| H2b | 阴离子构型熵（只在阴离子之间归一化） | + | 硫银锗矿中阴离子位无序 |
| H3 | 骨架阳离子半径失配 δ = sqrt(Σ xᵢ (1 − rᵢ/r̄)²)，rᵢ 用 pymatgen `Element.average_ionic_radius` | + | 键长畸变（Zeng 2022） |
| H4 | 每化学式单位体积 V_cell/Z（只有 OBELiX 有晶格参数；要求论文内空间群相同） | + | 晶格膨胀，通道变宽 |
| H5 | 阴离子平均 Pauling 电负性（按阴离子分数加权） | − | 阴离子越软、越易极化，越快（Kraft 2017） |

## 统计

- **主统计量**：每篇论文内的 Spearman ρ_p（变量, log σ），再对论文等权平均，得到 ρ̄。
  - 置信区间：按论文 bootstrap 5000 次，种子 61112。
  - 多重比较：6 个假设，Bonferroni 区间为 1 − 0.05/6。
- **判定**："论文内部得到支持" = Bonferroni 区间不含 0，且方向符合预期。H1 是双侧检验，只要区间不含 0 即可。
- **敏感性（描述性）**：
  - 按 (n_p − 2) 加权的 ρ̄；
  - 固定效应的合并 Spearman（变量和 log σ 都先在论文内去均值）；
  - 方向一致的论文比例；
  - 按化学类别（氧化物、硫化物）分别报告。
- **H1 的最优值检验（描述性）**：论文内去均值后，对 Li 分数做二次回归，看二次项的符号和区间。
- **对照**：
  - 阴性对照：随机噪声变量。论文内部至少 3 个不同值，所以每条记录独立抽取。
  - 阳性对照：用 log σ + 噪声（SD 1 dex 和 2 dex）当作"变量"，检验流程能否检出。
- **跨论文对照（描述性）**：同样 6 个变量，不分论文，直接与 log σ 做 Spearman，看它和论文内部的结果差多少。

## 解释边界

- 论文内的成分系列是作者设计的，常常同时改变好几个量。比如异价掺杂会同时改变 Li 含量和骨架阳离子熵，变量之间相关，单个假设的结果不能当作因果。
- 只能解释家族内部的差异，管不到家族之间的差异。
- 构型熵和半径失配都由名义组成计算，不知道实际的位点占据。
- 平均离子半径不区分价态和配位数，是粗略的近似。
- 室温记录里多数不知道是体相还是总电导率；同一篇论文内一般口径一致，但不保证。

## Results (2026-11-12, see reports/round12_within_paper_series.md)

- Sample: 101 papers / 617 units (2 mixed-class papers excluded).
- Controls behave: random noise ρ̄ −0.04; label + 1 dex noise ρ̄ 0.45; label + 2 dex noise ρ̄ 0.26.
- H1 Li fraction: ρ̄ 0.218 [0.059, 0.374], Bonferroni [0.008, 0.415], supported. Leave-one-paper-out range 0.207–0.236. The effect is concentrated in LLTO, argyrodite, garnet and NASICON series. The quadratic (optimum) term is −67 [−264, 2.1], not confirmed.
- H2a −0.009, H3 −0.117 (opposite to expectation), H4 +0.052: not supported.
- H2b (11 papers) and H5 (12 papers): not supported and underpowered.
- Cross-paper |ρ| for H2b, H4 and H5 is 0.27–0.29 but near 0 within papers, so those cross-paper associations reflect family differences.
