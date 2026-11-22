# 第 21 轮预先登记：筛选 Δd 遗漏的候选快离子导体（BVEL13k 候选池）

2026-11-12，用户批准（"筛选出 Δd 遗漏的新型快速导体"）。写于计算之前。ESB 按规格书 v1.0，不调参。

## 回顾性依据（LiTraj，已完成）

在独立的 DFT 数据上，ESB 排在前 30%、但被 Δd 筛选规则（Δd > 0.65 Å）淘汰的 310 条路径中，70% 的 DFT 能垒 < 0.5 eV（全体为 45%）。

## 候选池

- LiTraj BVEL13k：12,807 个 Materials Project 含 Li 化合物，均为有序结构，附 BVSE 渗流能垒 E_1D/E_2D/E_3D。
- 过滤条件：
  - 去掉含易变价过渡金属的化合物，即 V, Cr, Mn, Fe, Co, Ni, Cu, Mo, Ru, Rh, Pd, Os, Ir, Pt, Au, Ag。这些多为电子导体，不适合做固态电解质；
  - 晶胞原子数 ≤ 100；
  - Li 原子数 ≥ 2。

## 计算

- **ESB_3D**：规格书 v1.0。跳跃对的 Li–Li 距离 ≤ 7 Å，对称等价的跳跃对只算一次，用周期并查集判断三维渗流。
- **Δd_3D**：作者的筛选代码（逐位复现的 dd_fast，默认参数）。为节省时间，只对 ESB_3D 排在池内前 20% 的结构计算。
- **交叉核对**：BVEL13k 自带的 BVSE 三维渗流能垒 E_3D，以及 LiTraj nebDFT2k 中同一材料的 DFT-NEB 能垒（如果有）。

## 候选定义（事先写定）

- **"Δd 遗漏的候选"** = ESB_3D 排在池内前 10%，且 Δd_3D > 0.65 Å（被作者的筛选规则淘汰）。
- 对照组 = ESB_3D 前 10% 且 Δd_3D ≤ 0.65 Å（两者都选中）。
- 按 ESB_3D 从低到高输出候选清单，附 BVSE E_3D 和已有的 DFT 信息。
- **候选只是计算筛选结果**：热力学稳定性、电子带隙和 DFT/AIMD 验证都需要另外做。

## Results (2026-11-12)

- Pool 1,834; ESB_3D finite for 1,499 (335 non-percolating within 7 Å, no errors). Δd_3D (dd_fast) on the ESB top 20% (299): all finite, 13 > 0.65 Å, median 0.34 Å.
- **Pre-registered "Δd-missed" set (ESB top 10% = 149, Δd_3D > 0.65 Å): only 4 structures.** The 0.65 Å rule is lenient at structure level; ESB and Δd agree on 145/149 of ESB's top picks.
  - mp-985592 Li6PS5Cl (argyrodite, known superionic; ordered MP approximant): Δd_3D 0.691 → rejected by Δd; ESB rank 9.4%; BVSE E_3D 0.29 eV.
  - mp-4586 LiAlTe2 (I-42d): Δd_3D 0.895; BVSE 0.22 eV. Plausible; literature/stability unchecked.
  - mp-559238 CsLi2BS3: Δd_3D 1.22; BVSE 1.04 eV → likely ESB false positive.
  - mp-1180548 LiIO3 (Cmcm, Li–Li 2.09 Å, likely hypothetical): ESB rank 1 (−0.17) on a 6.6 Å 3D-closing hop; BVSE E_1D 0.13 but E_3D 3.11 → ESB artefact.
- Group BVSE E_3D < 0.5 eV share [Wilson 95%]: Δd-missed 2/4; selected by both 29.7% [22.8, 37.5]; rest 14.9%; whole pool 14.6%.
- Known conductors: Li3N rank 0.7% (1st), Li4GeS4 6.9%, Li3PS4 8.3%, Li6PS5Cl 9.4%, Li7P3S11 16.5%, LLZO 19.9%. NASICON LTP mostly non-percolating within 7 Å (vacant M2 sites are not modelled by either descriptor).
- Exploratory (not pre-registered), pool structures with finite ESB_3D: Spearman vs BVSE E_3D — ESB_3D 0.708, Ec_3D 0.689, hop_3D 0.409; partial ESB|hop 0.639. Vs LiTraj DFT min E_m (212 materials) — ESB_3D 0.362, Ec_3D 0.439, hop_3D 0.225. 114 structures have ESB_3D < 0; at path level (LiTraj) negative-ESB hops are 74.8% DFT-low vs 45.3% overall, so negative values are mostly a valid signal.
- Caveat: BVSE and ESB are both electrostatic, so agreement with BVSE is partly shared method, not independent validation. No stability or band-gap data in BVEL13k.
