# v5.3 评审指南

本文件给外部评审一个最短入口。当前仓库是**证据与代码仓库**，不是已完成的论文包；论文状态见 `PAPER_STATUS.md`。

## 1. 先确认当前结论

当前唯一数据源是 `v5.3 / OARC-v4` 的 `CERT15 [2704..2767]`：

- 运行 `19,124.23s`，`10` seeds × `64` episodes，零缓存复用。
- `ALL_4_COHERENT_GATES_PASS = False`。
- `Gate_V53_SingleArm_Core = False (4/5)`。
- `Gate_V53_Component_Ablations = True`。
- `Gate_V53_PHY_CrossLayer = True`。
- `Gate_V53_TSCAI_MultiRegime = False (4/5)`。
- 总计 `16/18` 子判据、`30/30` 预注册 Holm 检验通过。
- 唯二未过：`BLER20 Worst-Stress = 82.34% < 85.0%`；`TSCAI +6.0ms = 89.38% < 90.0%`（`143/160`，差 1 个 rollout）。

主臂 `Asym_v5_r5`：标称 `100.00% (0/1920)`、AET `72.72%`、W-UE `64.16%`、3-Stress `90.89%`、Raw `99.22%`、CF batch override `57.07%`。

## 2. 十分钟阅读路径

1. `PAPER_STATUS.md`：先确认论文尚未成稿，旧稿不得用于投稿评审。
2. `docs/figures_v53_cert15/README.md`：看当前 CERT15 图表包和主表；**不要打开 `docs/figures_cn` 当作当前结果**，那是 `v4.6` 旧图。
3. `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/REPORT_V53_CERT.md`：看门禁裁定、主表、VQ 消融、PHY、TSCAI、CF 审计。
4. `PROTOCOL_V5_3_CERT15.md`：看精确执行命令、预执行锁和单次盲测约束。
5. `summary_v53_cert.json`：看机器可读的 `gates`、`elapsed_seconds`、CI 和逐臂结果。
6. `V53_CERT_SHA256_LOCK.json`：看 `code_sha256`、`checkpoints_and_rules_sha256`、`outputs_sha256` 是否完整。
7. `r20_6g_tsn/artifacts/final_certification/`：看最终认证与运行索引。
8. `r20_6g_tsn/std_rl/v5_3_unified_study.py`、`oarc_v4_crosslayer.py`、`r20_6g_tsn/tests/test_v5_3_hardening.py`：看实现与测试覆盖。
9. `REPRODUCE_V53.md`：看依赖、输入、审计方式与“不得重跑 CERT15”的边界。
10. `python tools/audit_v53_cert15.py`：只读重算主表 10 个指标并核对 `18/18` 锁；不重跑 CERT15。

## 3. Claim 与证据对照

| 主张 | 精确字段路径 | 当前结果 | 禁止声称 / 边界 |
|---|---|---|---|
| VQ 提升压力鲁棒性、Raw 自治和 OLLA 恢复 | `summary.tests.component_ablations.Abl_SamePID_VQ_{Stress3,RawMet,PHYOLLA}_Asym_vs_AsymNoVQ.mean_diff / ci95 / p_holm_str` | 3-Stress `+6.41 pp`、Raw `+31.15 pp`、OLLA `+42.50 pp`，均 Holm 显著 | 不能写“VQ 全面提升效率”；AET `+1.91 pp`、W-UE `+1.32 pp` 的 Holm `p=0.097`，不显著 |
| 训练-部署解耦可缓解 Shield Addiction | `summary.raw_agg.Shield_v5_Raw.all_slas_met_frac`；`summary.raw_agg.Asym_v5_Raw.all_slas_met_frac`；`summary.phy_agg.phy_m0_sinr_nom.Asym_v5_r5.met`；`summary.phy_agg.phy_m0_sinr_olla.Asym_v5_r5.met` | Shield Raw `68.65%` vs Asym `99.22%`；PHY Nom `96.88%`、OLLA `87.81%` | `ALL_4=False`；`TSCAI +6ms=89.38%`；这不是硬安全证书，也不是“全门禁通过” |
| 主臂相对规则/线性基线有 AET 优势 | `summary.tests.core_single_arm.Core_AET_vs_{LinearIdx,HybridSlack,VQDPP_v52Tuned,MLWDF_v52Tuned,CG}.mean_diff / p_holm_str` | 胜 `LinearIdx +4.53 pp`、`HybridSlack +4.07 pp`、`VQDPP +12.15 pp`、`MLWDF +10.75 pp`、`CG +21.16 pp` | 不能写“全表 Pareto 最优”；`RD` 的 3-Stress/Raw/CF 更好，`r3` 的 AET 更高 |
| 跨层边界已刻画 | `summary.sh_agg.imp_high_bler_20pct.Asym_v5_r5.all_slas_met_frac_mean`；`summary.nb_agg.nonbler_periodic_tscai_drift.Asym_v5_r5.met`；`summary.sw_agg.tscai_pos_6ms.Asym_v5_r5.met`；`summary.cf_agg.Asym_v5_r5.nom_tscai_false_triggers_mean` | BLER20 `82.34%`；TSCAI +4.15ms `99.06%`；+6ms `89.38%`；零误触发 | 单小区、64 episodes、抽象仿真；没有硬件/ns-3/OAI；BLER20 全 19 臂最高仅 `82.81%` |
| CF 审计完整 | `summary.cf_agg.Asym_v5_r5.cbf_true_override_frac / ci95`；`summary.cf_agg.Asym_NoVQ_SamePID_v5_r5.cbf_true_override_frac`；`summary.exploratory_diagnostics.Expl_Asym_vs_AsymNoVQ_CF10x64_BatchOvr` | Asym `57.07%`；NoVQ `11.09%`；V46_VQ `54.73%`（`p=0.896`） | 高 override 的控制/切换成本未建模；counterfactual 不等于真实因果 |
| 主臂是“平衡臂”，不是 Pareto 支配解 | `summary.ind_agg.*.async_event_rate_mean`；`summary.main_ci.*.stress3_ci.mean` | Asym AET `72.72%`/3-Stress `90.89%`；V46_VQ `72.75%/91.20%` 略高；RD 3-Stress `92.92%`；r3 AET `77.12%` | 不能说 `Asym` 支配 `RD/r3/V46_VQ`；当前没有 `Asym vs RD/r3` 的正式 head-to-head |

**三条绝对不要写的句子**

1. `ALL_4_COHERENT_GATES_PASS = True`：当前是 `False`，`Core=False (4/5)`、`TSCAI=False (4/5)`。
2. `VQ significantly improves AET and W-UE`：两项都是 Holm `p=0.097`，不能称显著。
3. `Asym Pareto-dominates RD/r3`：RD 的 3-Stress/Raw/CF 更好，r3 的 AET 更高；V46_VQ 在两个轴上都略高于 Asym。

## 4. 评审时最该问的问题

- 为什么主臂是 `Asym`，而不是 `RD` 或 `Asym_v5_r3`？当前没有 `Asym vs RD/r3` 的正式 head-to-head 检验。
- `BLER20` 的 85% 阈值在该切片上全 19 臂最高只有 `82.81%`，这是方法失败还是门禁设计失败？
- `TSCAI +6ms` 只差 1 个 rollout，32 episodes × 5 seeds 的功效是否足够？
- `57.07%` batch override 的切换成本、控制面开销和工业稳定性影响是什么？
- 没有外部 SOTA 学习基线和系统级验证，`6G-TSN` 的说法应限定在什么范围？

## 5. 已上传与未上传的边界

已上传：

- `v5.3 CERT15` 全部 8 个核心文件；
- `v5.3 DEV64` 全部 8 个文件；
- `final_certification`；
- `std_rl`、`hetero_vq`、`multistation_vq` 源码和 216 个测试；
- 主脚本依赖的 6 个训练 bundle/规则输入（本文件同批补齐）；
- `docs/figures_v53_cert15/`：当前 CERT15 的 5 张图 + `table1_main_arms.{csv,md}`；
- `tools/audit_v53_cert15.py`：只读重算 10 个主表指标并核对 `18/18` 锁；
- 论文状态、本评审指南、复现说明、旧版存档稿和旧蓝图。

未上传：

- `P2 CERT14`、`v4.6`、`v4.5`、`v4 C8` 的大体积历史 artifacts；仅保留文档引用和 `P2` 的 summary。不要把这些旧目录的缺失误判为当前 CERT15 证据缺失。
- `tmp/`、`.research_scratch/`、`r20_6g_tsn/research_runtime/`：本地临时/运行时目录，不属于仓库内容。
- `docs/figures_cn/` 是 `v4.6` 旧图，不是当前 CERT15 图表包；该目录已加归档说明，不能与 CERT15 混用。

## 6. 结论

当前材料足够做**进展与质量评审**：能看清研究问题、方法、实验执行、统计口径、失败边界和代码结构。  
当前材料**不足以做顶刊 artifact evaluation 或完整独立复现**：缺 clean-room 容器/CI、当前论文稿、外部 SOTA 与系统级验证；CERT15 本身也已冻结，不能重跑。
