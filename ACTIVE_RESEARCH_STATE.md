# 当前研究状态

<!-- one_screen_progress:start -->
更新于 2026-12-01（**已完成 `v5.3` 统一跨层研究唯一一次零缓存复用最终盲测 `CERT15 [2704..2767]`（`N = 64`，`10` 种子，耗时 `19,124.23s`，`reused_v52_dev_cache_sha256 = {}`），确立论文唯一统一、独立、完整数据源；全部 `96/96` 历史锁 + `17/17` `v5.2` 存档锁 + `22/22` `v5.3 DEV` 锁 + `18/18` `v5.3 CERT15` 锁均通过逐比特核验无损。原样报告盲测裁定：4 组门禁中 **`Abl=True`、`PHY=True`**、**`Core=False (4/5)`、`TSCAI=False (4/5)`**（`ALL_4_COHERENT_GATES_PASS = False`），总计 **`16/18` 子判据与全部 `30/30` 预注册 Holm 检验全过**，唯二未过均为点估计阈值微弱惜败——`BLER20 Worst-Stress = 82.34% < 85.0%`（该盲测切片全 19 臂最高仅 `82.81%`）与 `TSCAI +6.0ms = 89.38% < 90.0%`（`143/160` 仅差 1 次 rollout，仍胜 `NoTrack +89.38 pp`）；严格按协议冻结封板、不重跑不改阈，后续仅基于 `v5.3 CERT15` 单一数据源推进图表与文稿**）。

---

## 零、`v5.3 (OARC-v4)` 最终唯一盲测确认总览（`CERT15 [2704..2767]`, `N = 64`, 零缓存复用 — 永久冻结为论文唯一数据源）

- **核心锁定入口**：
  - 锁定协议：[`PROTOCOL_V5_3_CERT15.md`](r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/PROTOCOL_V5_3_CERT15.md)（SHA-256 `22f2633cf7b8...`）· 完整盲测报告：[**`REPORT_V53_CERT.md`**](r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/REPORT_V53_CERT.md) · 汇总 JSON：[`summary_v53_cert.json`](r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/summary_v53_cert.json) · SHA-256 冻结清单：[`V53_CERT_SHA256_LOCK.json`](r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/V53_CERT_SHA256_LOCK.json)（`18/18` 锁，`reused_v52_dev_cache_sha256 = {}`）
  - 开发预检与代码：[`REPORT_V53_DEV.md`](r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/REPORT_V53_DEV.md) · [`v5_3_train_asym_novq.py`](r20_6g_tsn/std_rl/v5_3_train_asym_novq.py) · [`v5_3_unified_study.py`](r20_6g_tsn/std_rl/v5_3_unified_study.py) · [`oarc_v4_crosslayer.py`](r20_6g_tsn/std_rl/oarc_v4_crosslayer.py) · [`test_v5_3_hardening.py`](r20_6g_tsn/tests/test_v5_3_hardening.py)（连同 `test_v5_oarc_v4_crosslayer.py` `10/10` 全过）· [`docs/P0_HYGIENE_THEORY_AND_ERRATA_20261130.md`](docs/P0_HYGIENE_THEORY_AND_ERRATA_20261130.md)
- **`CERT15` 逐门禁原样裁定（不改阈、不补跑、不混用旧版数字）**：
  1. **`Gate_V53_SingleArm_Core = False`（`4/5` 子项通过；`8/8` Holm 检验全过）**：
     - `Asym_v5_r5` 标称分布内达 **`100.00%`（`0/1920` 失守，`64/64` 回合全过，`CP95 >= 95.4%`）**、`72.72% [71.33, 74.24]` AET、`64.16%` W-UE、`90.89%` 3-Stress、`99.22%` Raw All-Met。
     - AET 显著胜全部 5 组同前端/标准基线：`LinearIdx (+4.53 pp)`、`HybridSlack (+4.07 pp)`、`VQDPP_v52_Tuned (+12.15 pp)`、`MLWDF_v52_Tuned (+10.75 pp)`、`CG_Type1_PF (+21.16 pp)`（均 `64/0/0, Holm < 2.0e-3`）；`3-Stress` 显著胜 `Static (+2.19 pp, Holm=0.0055)` 与 `Shield (+7.60 pp, Holm<2.0e-3)`；`Raw Met` 显著胜 `Shield (+30.57 pp, 99.22% vs 68.65%, Holm<2.0e-3)`。
     - **唯一未过子项**：`Worst-Stress`（`BLER20`）点估计 **`82.34% [72.81, 91.41]`** 低于预注册 `85.0%` 筛选线（`-2.66 pp`）；同期该切片上全部 19 臂（含 `RD 82.66%`、`V46_VQ 82.19%`、`VQDPP_v5 82.81%`）均未达 `85%`，为外生信道抽样硬度所致。
  2. **`Gate_V53_Component_Ablations = True`（`4/4` 全过；双侧夹击零混杂 VQ 证明完美复现）**：
     - **同训练器同 PID（`lam_max=2.2`）零混杂 VQ 消融（`Asym` vs `Asym_NoVQ_SamePID`）**：3 项安全/鲁棒主轴全过 Holm——`Raw All-Met` **`+31.15 pp [+15.57, +47.76]`**（`99.22% vs 68.07%`, `Holm < 2.5e-3`）、`m0 SINR-OLLA` **`+42.50 pp [+31.72, +53.75]`**（`87.81% vs 45.31%`, `Holm < 2.5e-3`）、离散 `3-Stress` **`+6.41 pp [+2.76, +10.42]`**（`90.89% vs 84.48%`, `Holm = 0.0025`），`m0 SINR-Nom` 探索项 `+23.91 pp`，且 `AET` 亦略高 `+1.91 pp`（`raw p=0.0485, Holm=0.097`）。
     - **8× 激进 PID 无 VQ 锚点（`Asym` vs `V46_NoVQ_AggPID`）**：`AET +9.19 pp [+7.00, +11.37]` 与 `m0 SINR-OLLA +31.25 pp [+21.25, +41.56]`（均 `Holm < 2.5e-3`）。
     - **信用归因与干预放松**：`Asym vs Naive_Matched` AET **`+1.74 pp`**（`Holm=0.0120`）、`vs UnifBack3` **`+3.63 pp`**（`Holm<2.5e-3`）；`SafeDef vs SlackRetry` 在 `BLER20` 保留 **`+4.84 pp`** 缓冲（`Holm=0.0040`）。
  3. **`Gate_V53_PHY_CrossLayer = True`（`4/4` 全过；`8/8` Holm 检验全过，优于 `DEV64`）**：
     - `m0 SINR-Nom` **`96.88% [92.97, 99.69]`**（胜 `CG3 +40.62 pp`，AET 胜全部同前端基线 `+1.46..+13.29 pp`），零 `DynV` 标称税（`NoLA 87.81% >= Static_NoLA 86.88%`），`m0 SINR-OLLA` **`87.81% [80.16, 94.38]`**（胜 `Static_NoLA +44.69 pp`、胜 `CG3 +67.50 pp`），`m5 SINR-Nom` **`80.00%`**（明确按机制有效性表述，不宣称 99.5% 部署级保证）。
  4. **`Gate_V53_TSCAI_MultiRegime = False`（`4/5` 子项通过；`6/6` Holm 检验全过）**：
     - `+4.15 ms (N=64)` **`99.06% [97.03, 100.00]`**（胜 `NoTrack 0.00%` `+99.06 pp`, `64/0/0`），`+4.15±0.5 ms Recover` **`93.75%`**，且 `nominal_inf (10×64)` / `Burst` / `-2ms` / `+2ms` 严格 **`0` 误触发**。
     - **唯一未过子项**：`+6.0 ms (N=32)` 为 **`89.38%`**（`143/160` 仅差 1 次 rollout 距 `90.0%` 差 `-0.62 pp`，仍显著胜 `NoTrack 0.00%` `+89.38 pp`, `Holm < 1.5e-3`，且高于 `LinearIdx 85.62%` 与 `VQDPP_v52 71.88%`）。
  5. **全量 `10×64` CF 审计与帕累托格局**：`Asym_v5_r5` 批次改写率 **`57.07% [40.92, 73.16]`**（中位数 `62.8%`，授权不变 `69.99%` / 同 UE `95.88%`），`V46_VQ_v5_r5` 为 **`54.73% [34.24, 75.00]`**（差 `-2.34 pp [-31.68, +26.65], p = 0.896`），`RD_v5_r5` 为 **`14.07%`**（`92.92%` 3-Stress / `70.54%` AET），完整刻画效率—鲁棒性—干预率帕累托权衡。
- **硬边界**：实验验证阶段现已 100% 封板冻结；后续图表重绘与论文撰写必须**唯一引用 `v5.3 CERT15`**（严禁与 `P2 CERT14` 或 `DEV64` 混版），并严禁再动用新 `CERT` 切片。

---

## 一、主线 B 最终盲测确认总览（`CERT14 [2640..2703]`, `N = 64` — 已冻结存档）

- **核心锁定入口**：
  - 冻结协议：[`PROTOCOL_P2.md`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/PROTOCOL_P2.md) · 完整盲测报告：[**`REPORT_P2_CERT14.md`**](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/REPORT_P2_CERT14.md) · 汇总 JSON：[`summary_p2_cert14.json`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/summary_p2_cert14.json) · SHA-256 冻结锁：[`P2_CERT14_SHA256_LOCK.json`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/P2_CERT14_SHA256_LOCK.json)
  - 6 页投稿蓝图与 P0 理论/勘误闭环：[`docs/ICC_GLOBECOM_6PAGE_PAPER_BLUEPRINT.md`](docs/ICC_GLOBECOM_6PAGE_PAPER_BLUEPRINT.md) · [`docs/P0_HYGIENE_THEORY_AND_ERRATA_20261130.md`](docs/P0_HYGIENE_THEORY_AND_ERRATA_20261130.md)
  - 4 张出版级矢量图（均通过双层零溢出/零重叠与无内部代号校验）：[`fig1_system_timing_arch.svg`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/figures/fig1_system_timing_arch.svg) · [`fig2_pareto_and_shield_addiction.svg`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/figures/fig2_pareto_and_shield_addiction.svg) · [`fig3_load_sweep_and_pdcch.svg`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/figures/fig3_load_sweep_and_pdcch.svg) · [`fig4_phy_sinr_olla_and_nonbler.svg`](r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130/figures/fig4_phy_sinr_olla_and_nonbler.svg)

### 核心盲测结论（`CERT14`, `N = 64`, `10` 种子, `4,000` 次分簇配对自助法 + 组内 Holm `FWER <= 0.05`）
1. **主确认族 `Gate_P2_Primary = True`（`4/4` 全过）**：
   - `AsymCredit_r5` 标称分布内达 **`99.90%` All-Met**（`1,918/1,920` 达标：**`0` 次 CPT 失守**，仅 `2` 次 PVI 各差 1 帧）、`72.38%` AET、`63.79%` W-UE、`83.65%` 3-Stress、`99.38%` 无屏障 `Raw Met`。
   - 显著胜出全部等预算基线：`LinearIdx_CEM_r5` **`+4.41 pp [+3.05, +5.76]`**（`64/0/0`, W-UE `+3.27 pp`, 3-Stress `+7.55 pp`）、`Hybrid_CG_Slack_EDF_r5` **`+4.81 pp [+3.67, +6.04]`**（`64/0/0`, W-UE `+4.74 pp`, 3-Stress `+15.68 pp`, 无屏障 `99.38% vs 85.37%`）、`CG_Type1_PF` **`+21.08 pp [+19.82, +22.44]`**（`64/0/0`），以及探索项 `CEM_MLP_r5 (+5.63 pp)`、`Hybrid_CG_Strict_EDF (+12.88 pp)`（均 `Holm < 5.0e-3`）。
   - `OARC-DynV` 相对 `Static` 在 `3-Stress` 净增 **`+4.22 pp [+1.98, +6.77]`**（`33/26/5`, `Holm < 1.0e-3`），标称代价 **`+0.01 pp`**（零税）。
2. **副机制与真实性确认族 `Gate_P2_Secondary_Mechanism = True`（`6/6` 全过）**：
   - **解耦防“屏障依赖症”**：无屏障 `Raw All-Met` **`99.38% vs 65.05%`（`+34.32 pp [+16.93, +53.28]`, `63/1/0`, `Holm < 1.5e-3`）**；`r = 3` 3-Stress **`78.80% vs 68.18%`（`+10.62 pp`, `Holm < 1.5e-3`）**且改写率低 `5.4×`（`6.40% vs 34.76%`）；连 `r = 5` 的 `10 s Recov28%` 也领先 **`+13.44 pp`**（`87.50% vs 74.06%`）。
   - **连续 SINR 余量 BLER + Chase + 真实闭环 OLLA**：`SINR-Nom`（`11.50%` 实测 BLER）上 AET 胜 `LinearIdx_CEM (+3.89 pp)` 与 `HybridSlack (+6.76 pp)`（均 `64/0/0`），且逐流 `Met%` **`69.22% vs CG 46.88% (+22.34 pp)`**、`AET +16.38 pp`；`SINR-OLLA`（`22.68%` BLER）上 `OARC-DynV` 胜 `Static` **`+7.03 pp [+2.66, +12.34]`**（`25.62% vs 18.59%`, `Holm = 0.0025`, 全组第 1）。
   - **非 BLER 冲击、负载与 PDCCH 适用边界**：`NonBLER Async Burst` 达 `100.00% Met`、零 `DynV` 误触发税（`42.45% vs 42.45%`），胜 `LinearIdx_CEM (+3.15 pp)` 与 `HybridSlack (+2.24 pp)`；`NonBLER TSCAI Drift` 下 `OARC-DynV` 的 `EMRI` 抬升 `PVI +1.66 pp`（`96.76% vs 95.10%`）；`0.50×..1.50×` 负载下 `0.50×` 达 `87.60%`（`r=3: 90.05%` vs 无保护上限 `97.99%`），高载非线性优势扩大至 `+4.26..+4.42 pp`；放宽 PDCCH 至 `6–8 DCI` 时 `LinearIdx_CEM` 收敛至 `89.48%`（`-0.35 pp, p=0.709`，诚实边界一致复现）。

---

## 二、当前阶段状态与下一步可选工作

- **实验验证阶段已 100% 闭环并冻结**（`DEV [1016..1079]` P1-1..P1-4 全量开发验证 + `CERT14 [2640..2703]` P2 单次最终盲测确认均已完结；不额外消耗新 `CERT` 切片）。
- **下一步自然衔接（待用户确认启动）**：直接基于冻结的 `P2 CERT14` 单一数据源、4 张出版级 SVG 图与 [`docs/ICC_GLOBECOM_6PAGE_PAPER_BLUEPRINT.md`](docs/ICC_GLOBECOM_6PAGE_PAPER_BLUEPRINT.md)，撰写 **6 页 IEEE GLOBECOM 2027 英文会议稿（`IEEEtran` LaTeX / Markdown）** 与对应**中文硕士论文章节**。

---

## 三、开发期与历史永久冻结存档（全部 `96/96` SHA-256 锁完整保留）

- **P1 开发期验证（`DEV [1016..1079]`, `N = 64`）**：[P1-1/2 (`REPORT_P1_1_2`)](r20_6g_tsn/artifacts/p1_credit_and_index_20261129/REPORT_P1_1_2.md) · [CPG-v2 (`REPORT_CPG_V2`)](r20_6g_tsn/artifacts/p1_credit_and_index_20261129/REPORT_CPG_V2.md) · [P1-B1 (`REPORT_P1_B1`)](r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/REPORT_P1_B1.md) · [P1-3/4 (`REPORT_P1_3_4`)](r20_6g_tsn/artifacts/p1_3_4_credibility_20261130/REPORT_P1_3_4.md)。
- **`v4.6-ExactCredit-CPPO`（`CERT13 [2576..2639]`, `9` 锁）**：[RELEASE_MANIFEST_V46](r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128/RELEASE_MANIFEST_V46_EXACT_CREDIT_CPPO.md) · [REPORT_CERT13](r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128/REPORT_CERT13.md)（勘误已记：`_prot_skip_hist` 未清空跨周期缓存，主线 B 已替换为零滞后 `AsymCredit-CPPO`）。
- **`v4.5-StdRL`（`CERT12 [2512..2575]`, `11` 锁）**：[RELEASE_MANIFEST_V45](r20_6g_tsn/artifacts/v45_stdrl_successor_20261127/RELEASE_MANIFEST_V45_STDRL.md) · [只读审计](r20_6g_tsn/artifacts/v45_stdrl_readonly_audit_20261128/REPORT_READONLY_AUDIT.md)。
- **`v4` `CEM-ES + OARC-DynV`（`CERT1..CERT11 [2000..2511]`, `63` 锁）**：[C8 `v4` Freeze (`CERT11`)](r20_6g_tsn/artifacts/hetero_vq_v4_stage_c8_final_freeze_20261127/FREEZE_MANIFEST_V4_SUBMISSION_READY.md)（完整 `CERT1..11` 分阶段入口见 [`CURRENT_DELIVERY.md`](CURRENT_DELIVERY.md)）。
<!-- one_screen_progress:end -->
