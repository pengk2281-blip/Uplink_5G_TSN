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
2. `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/REPORT_V53_CERT.md`：看门禁裁定、主表、VQ 消融、PHY、TSCAI、CF 审计。
3. `PROTOCOL_V5_3_CERT15.md`：看精确执行命令、预执行锁和单次盲测约束。
4. `summary_v53_cert.json`：看机器可读的 `gates`、`elapsed_seconds`、CI 和逐臂结果。
5. `V53_CERT_SHA256_LOCK.json`：看 `code_sha256`、`checkpoints_and_rules_sha256`、`outputs_sha256` 是否完整。
6. `r20_6g_tsn/artifacts/final_certification/`：看最终认证与运行索引。
7. `r20_6g_tsn/std_rl/v5_3_unified_study.py`、`oarc_v4_crosslayer.py`、`r20_6g_tsn/tests/test_v5_3_hardening.py`：看实现与测试覆盖。
8. `REPRODUCE_V53.md`：看依赖、输入、审计方式与“不得重跑 CERT15”的边界。

## 3. Claim 与证据对照

| 主张 | 主要证据 | 当前边界 |
|---|---|---|
| VQ 提升压力鲁棒性、Raw 自治和 OLLA 恢复 | 同 PID `Asym_NoVQ_SamePID`：Raw `+31.15 pp`、OLLA `+42.50 pp`、3-Stress `+6.41 pp` | AET `+1.91 pp`，Holm `p=0.097`；W-UE 也不显著；不能写成“VQ 全面提升效率” |
| 训练-部署解耦可缓解 Shield Addiction | `Shield_v5_Raw=68.65%` vs `Asym=99.22%`；PHY Nom `96.88%`、OLLA `87.81%` | `ALL_4=False`；`TSCAI +6ms=89.38%`、`m5 SINR-Nom=80%`，不是硬安全证书 |
| 主臂相对规则/线性基线有 AET 优势 | AET 胜 `LinearIdx +4.53 pp`、`HybridSlack +4.07 pp`、`VQDPP +12.15 pp`、`MLWDF +10.75 pp`、`CG +21.16 pp` | 不是全表 Pareto 最优；`RD` 在 3-Stress/Raw/CF 更好，`r3` 的 AET 更高 |
| 跨层边界已刻画 | `TSCAI +4.15ms=99.06%`；`BLER20=82.34%`；`+6ms=89.38%`；零误触发 | 单小区、64 episodes、抽象仿真；没有硬件/ns-3/OAI |
| CF 审计完整 | 全量 `10×64`；`Asym 57.07%` vs `V46_VQ 54.73%`（`p=0.896`）；vs `NoVQ 11.09%`（显著） | 高 override 的控制/切换成本未建模；counterfactual 不等于真实因果 |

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
- 论文状态、本评审指南、复现说明、旧版存档稿和旧蓝图。

未上传：

- `P2 CERT14`、`v4.6`、`v4.5`、`v4 C8` 的大体积历史 artifacts；仅保留文档引用和 `P2` 的 summary。不要把这些旧目录的缺失误判为当前 CERT15 证据缺失。
- `tmp/`、`.research_scratch/`、`r20_6g_tsn/research_runtime/`：本地临时/运行时目录，不属于仓库内容。

## 6. 结论

当前材料足够做**进展与质量评审**：能看清研究问题、方法、实验执行、统计口径、失败边界和代码结构。  
当前材料**不足以做顶刊 artifact evaluation 或完整独立复现**：缺 clean-room 容器/CI、当前论文稿、外部 SOTA 与系统级验证；CERT15 本身也已冻结，不能重跑。
