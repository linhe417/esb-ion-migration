# 第 24 轮预先登记：控制变量下，ESB 的累加部分单独与 Δd 比较

2026-11-13，用户要求（"控制变量那个 esb 的累加部分和 d 单独比较"）。写于计算之前。

## 目的

第 23 轮发现：ESB 超出 Δd 的部分，大部分在只保留每种元素最近原子（k = 1）时就已具备。这说明关键可能在"怎样把挤压合起来"，而不在多看邻居。本轮在控制其他变量的条件下，把 ESB 的累加部分单独与 Δd 比较。

## 控制的变量

所有变体满足以下条件：
- 在**同一个位置** x 上计算；
- 骨架相同：NEB 初态去掉迁移离子，不弛豫；
- **参考距离相同**：d_eq,e 取两端位点在作者 S5 截断内同元素邻居的平均距离，即作者 Δd 的 "mean" 定义；
- 都不含静电项。

记 c_j = d_eq,e(j) − r_j 为原子 j 的挤压量；c_e = d_eq,e − r_min,e 为元素 e 最近原子的挤压量。

## 变体阶梯（每次只改一处）

1. **Δd** = max_e c_e，即作者的形式，不截断为 0。
2. Σ_e max(0, c_e)：最大改为求和，仍只看最近原子，线性。
3. Σ_e max(0, c_e)²：再改为平方。
4. Σ_j max(0, c_j)：所有原子求和，线性。
5. Σ_j max(0, c_j)²：所有原子求和、平方，即 ESB 空间位阻项 E_st(x)。
6. 第 5 项减去两端点的平均值：KRA 形式，即在 x 处取值的 ESB 位阻能垒。

说明：
- 对"取最大"而言，平方不改变排序，所以平方只有在求和之后才起作用。
- 第 1 → 2 步检验"跨元素求和"；
- 第 2 → 4 步检验"同元素的更多原子"（与第 23 轮对应）；
- 线性 → 平方检验"平方"。

## 位置

- **主设置：NEB 过渡态。** 用迁移离子在能量最高图像上的位置，骨架仍取初态。这是 Δd 的最佳条件，也就是作者基准使用的形式。
- **次设置：ESB 预测的过渡态。** 由完整 ESB 的截面最小最大搜索给出，不需要 NEB。

## 数据

- UMA 最终测试集：四种离子，目标 E_KRA；
- LiTraj：1,681 条 Li 跳跃，目标 DFT 能垒；
- UMA 发现集：只作描述。

## 判定

- **H_acc（主检验，NEB 过渡态）**：第 5 项（所有原子、平方求和）的 ρ 减去 Δd 的 ρ，95% 区间 > 0。须同时在以下两处成立：
  - UMA 最终测试集，用离子内 ρ 的加权平均；
  - LiTraj。
- 统计：按结构（UMA）或材料（LiTraj）bootstrap 2000 次，种子 61190。
- 描述性分析：
  - 第 1–6 项的 ρ；
  - 每一步的增量，即增益来自哪一步；
  - ESB 过渡态设置的结果。

## Results (2026-11-13)

- No errors.
- Checks:
  - our Δd@NEB-TS reproduces round-20 dd_NEB on LiTraj (Spearman 1.000);
  - v6@ESB-TS ≈ round-20 ESB steric-only (0.999);
  - our Δd@NEB-TS vs the authors' S1 Δd on the discovery subset: Pearson 0.55, the same level as before.
- **H_acc NOT SUPPORTED** (it needed both data sets). v5 − Δd at the NEB TS:
  - UMA final +0.11 [0.06, 0.16] (pass);
  - LiTraj +0.02 [−0.00, 0.04] (fail).
- ρ at the NEB TS, v1 → v6:
  - UMA final: 0.607, 0.608, 0.658, 0.639, 0.719, 0.725;
  - LiTraj: 0.498, 0.406, 0.500, 0.450, 0.520, 0.572.
- Steps at the NEB TS (UMA final / discovery / LiTraj):
  - max → linear sum over elements: +0.00 / −0.09 / −0.09 (never helps; hurts on LiTraj);
  - linear → squared: +0.05 / +0.10 / +0.09 (**the only step significant everywhere**);
  - nearest → all atoms (squared): +0.06 / +0.11 / +0.02 (n.s. on LiTraj);
  - end-site subtraction: +0.01 / −0.05 / +0.05 (helps only on LiTraj).
- The ESB-TS location gives the same pattern.
- Interpretation: a squared sum acts as a soft maximum. The largest contraction still dominates, but secondary contractions are added instead of discarded.
