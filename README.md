# 面向 6G-TSN 混合流的虚拟队列引导强化学习调度研究

项目研究工业设备共用上行资源时，基站怎样利用已知的契约与服务历史分配授权，使周期保护流与异步事件流按期通过 IEEE 802.1Qbv TSN 出口到达接收端。

## 评审与复现入口（`v9.1 PredVQ-RL` 双盲集 `CERT19` + `REP20` + 适配集中式 `Lyap-CPPO-PID` + 无验证泄露独立重训 + `v9_2_harqfix` 字节守恒 C++17 + `v9.2` 机制诊断 + `v9.3` Hou–Borkar–Kumar LDF 与 10× 可行性优先零 RL + 全链路 `409/409` SHA-256 锁）

- [外部评审指南](REVIEWER_GUIDE.md)：三分钟一键核查路径、无应用类别标签（`contract-only`）且 `0.00%` 事后改写的主方法 `PredVQ-RL`（`255` 有效学习参数）在主盲测集 `CERT19 [3000..3103]`（`Global Holm m=6: 6/6`）、零改动异回合复现集 `REP20 [4000..4103]`（`Global Holm m=5: 5/5`）、同控制面适配集中式约束强化学习基线 `Lyap-CPPO-PID`（`293` 有效参数，`0.00%` 改写，较更强 `FinalIter` 削减压力失败 `47%–48%`）、**字节守恒 C++17 协议栈修复审计 `v9_2_harqfix`**（`0 B` 丢失、`0/384` 零失配、`Exog. BLER20 93.2%`、`EESM-BLER20 90.5%`、双盲集同步跨栈机制差 `-2.31 pp`）、**`v9.3` Hou–Borkar–Kumar LDF / HARQ-LDF 与 10× 候选（`5.18M` 批/种子）可行性优先零 RL 对手 `PredVQ_1Batch_BnB_FF16`**（等外壳 `Standard_LDF` EESM20 跌至 `50.96%/41.35%`；零调参 `HARQ_LDF_Strict` 恢复 3-Stress `93.59%/92.63%` 与 EESM20 `+30.77/+35.57 pp` 而异步低 `16 pp`；6 参数贪心 `HARQ_LDF_Tuned` 达 `71.77%/86.22%` [`Bal. 79.00%`]；`10× FF16` 10/10 种子达 `100%` 验证集 SLA 且标称异步 `76.56%/76.32%` 略高 `+0.33 pp`，但 3-Stress 仅 `80.03%/77.50%`、EESM20 仅 `76.92%/67.40%`，20k 双池自助法下无验证泄露 `IndepRetrain_FinalIter` 仍显著领先 **`+13.08/+13.88 pp` 3-Stress 与 `+7.50/+12.12 pp` EESM20（$p_{\mathrm{2p}}=0.0001$）**；`Bal. = 0.5*(Async+3-Stress)` 下 `PredVQ-RL` 以 `85.12%/84.29%` 在 $w\in[0.00,0.97]/[0.01,0.97]$ 全段居首）、同优化器 `Linear46_CPPO` 与五项零重训只读机制诊断的完整核验总账。
- [**6.00 页 IEEE ICC / GLOBECOM 正式投稿论文（`IEEEtran` `main.tex` + `main.pdf`）**](paper/icc_globecom_maintrack/README.md) · [`main.tex`](paper/icc_globecom_maintrack/main.tex) · [`main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [伴随法医附录 (`COMPANION_FORENSICS.md`)](paper/icc_globecom_maintrack/COMPANION_FORENSICS.md) · [数值溯源、字体嵌入与严格 6 页自动核验](tools/verify_paper_numbers.py) · [`v9.1..v9.3` 七门禁溯源核验](tools/verify_paper_numbers_v9_1.py) · [双盲零泄漏 25 命令洁净室原生编译可运行复现包构建器](tools/build_anonymous_artifact.py)。
- [**`v9.1..v9.3` 双盲集、集中式 RL/LDF/10× 零 RL、字节守恒 C++17 修复与机制诊断锁定产物**](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`CERT19` 汇总 JSON](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) · [`REP20` 复现汇总 JSON](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) · [`v9.3` LDF 与 10× FF16 汇总 JSON](r20_6g_tsn/artifacts/v9_3_ldf_and_highbudget_zerorl_20261212/summary_v9_3_ldf_and_highbudget_zerorl.json) · [`Lyap-CPPO-PID` 双盲集汇总 JSON](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) · [双盲集 10 异种子独立重训只读汇总 JSON](r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json) · [双盲集 RL 归因只读补充对照汇总 JSON](r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json) · [字节守恒 C++17 `v9_2_harqfix` 与 20k 双池自助法审计 JSON](r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json) · [`v9.2` 五项只读机制诊断汇总 JSON](r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/summary_v9_2_mechanism_diag.json)。
- [论文状态](PAPER_STATUS.md)：核心程序、`409/409` SHA-256 锁定证据链、字节守恒 C++17 修复审计、`v9.2` 五项机制诊断、`v9.3` Hou–Borkar–Kumar LDF 与 10× 可行性优先零 RL 强对照，以及可读性重写后单/双盲双模式均精确 6.00 页 IEEE ICC / GLOBECOM `IEEEtran` 终稿均已完成闭环核验。

## 项目导航与长期目标

1. [当前研究状态](ACTIVE_RESEARCH_STATE.md)：单屏汇总当前 `v9.1` 冻结主线、证据认识论分层与现行红线（`v4..v9.1` 完整历史日志已归档至 [`docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md`](docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md)）。
2. [论文目标](THESIS_GOALS.md)：规定硕士论文长期研究职责、评价方式和证据边界。
3. [历史交付索引](CURRENT_DELIVERY.md)：按版本查阅历代实验（`v4..v9.1`、多工位基准、K-J1 与原 5G-TSN 复现）的原始协议与报告。

## 历史路线与按需查阅（已由 `v9.1` 主线演进取代，功能完整保留）

- 多工位连续作业基准：[多工位恢复说明](archive/reorganization/20261123_multistation_reference/README.md) · [连续作业结果](r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md) · [授权执行入口](tools/replay_vibration_pending_feedback.py) · [逐消息核对入口](tools/audit_vibration_pending_feedback.py)。
- 早期 5G-TSN 复现与 K-J1 无线研究：[原论文复现](reproduction/) · [K-J1 无线代码地图](r20_6g_tsn/README.md)（根目录 `run.py` 与 `requirements.txt` 完整保留早期 5G-TSN 复现与 PyTorch 迁移命令；当前 `v9.1` 主栈仅需 Python 3.10+ 标准库，无需 pip 安装）。
- [项目文献集](docs/literature/README.md) · [历史整理记录](archive/reorganization/20261103_project_cleanup/README.md)。各项实验的协议、原始凭证和结果均保存在 `r20_6g_tsn/artifacts/` 原路径。
