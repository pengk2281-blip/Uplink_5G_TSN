# 面向 6G-TSN 混合流的虚拟队列引导强化学习调度研究

项目研究工业设备共用上行资源时，基站怎样利用已知的契约与服务历史分配授权，使周期保护流与异步事件流按期通过 IEEE 802.1Qbv TSN 出口到达接收端。

## 评审与复现入口（`v9.1 PredVQ-RL` 双盲集 `CERT19` + `REP20` + 适配集中式 `Lyap-CPPO-PID` + 双盲集 10 异种子独立重训 + 双盲集 RL 必要性只读补充对照 + 全链路 `397/397` SHA-256 锁）

- [外部评审指南](REVIEWER_GUIDE.md)：三分钟一键核查路径、无应用类别标签（`contract-only`）且 `0.00%` 运行时改写的主方法 `PredVQ-RL`（`255` 有效学习参数）在主盲测集 `CERT19 [3000..3103]`（`Global Holm m=6: 6/6`）、零改动异回合复现集 `REP20 [4000..4103]`（`Global Holm m=5: 5/5`）、同控制面适配集中式约束强化学习基线 `Lyap-CPPO-PID`（参照 Bi et al. 2021 + Stooke et al. 2020，`293` 有效参数，`0.00%` 改写，较其更强末轮检查点 `FinalIter` 削减压力失败 `47%–48%`［同规则选模口径 `67%–68%`］，`0/288` 6 策略 C++17 零失配）、**双盲集只读 RL 必要性补充对照**（`NonCausal` 离线可达上界 `90.54%/90.70%`［`PredVQ-RL` 达上界 `84%`］；零 RL 精确 `PredVQ_1Batch_BnB` 落后 `+10.99/+10.54 pp` 3-Stress 与 `+2.75/+2.73 pp` Async、`PredVQ_2Batch_BnB` 4 槽前瞻跌至 `78.53%/77.24%`、`Causal_3Batch_RHC_LP` 异步落后 `22+ pp`；双盲集同优化器 `Linear46_CPPO` 较 CEM 提至 `92.24%/90.13%` 3-Stress 而 255w MLP 仍在双盲集提供 `+1.71/+1.89 pp` Async、`+1.76/+2.47 pp` 3-Stress、`+1.58/+1.83 pp` EESM-Nom 与 `+4.52/+5.58 pp` EESM-BLER20 显著增益）、双盲集 10 异种子独立重训（`99.94%` SLA、`92.98%/91.15%` 3-Stress、`0/96` 零失配）及 `DEV64` 16 常数逐个 OAT + Wilks-95% 64 次同时随机 `±20%` 联合敏感性与跨栈机制归因上的完整核验总账。
- [**6.00 页 IEEE ICC / GLOBECOM 正式投稿论文（`IEEEtran` `main.tex` + `main.pdf`）**](paper/icc_globecom_maintrack/README.md) · [`main.tex`](paper/icc_globecom_maintrack/main.tex) · [`main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [数值溯源、字体嵌入与严格 6 页自动核验](tools/verify_paper_numbers.py) · [`v9.1` 七门禁溯源核验](tools/verify_paper_numbers_v9_1.py) · [双盲零泄漏 19 命令洁净室原生编译可运行复现包构建器](tools/build_anonymous_artifact.py)。
- [**`v9.1` 双盲集、集中式 RL/必要性对照与 `DEV64` 归因锁定产物**](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`CERT19` 汇总 JSON](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) · [`REP20` 复现汇总 JSON](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) · [`Lyap-CPPO-PID` 双盲集汇总 JSON](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) · [双盲集 10 异种子独立重训只读汇总 JSON](r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json) · [双盲集 RL 必要性只读补充对照汇总 JSON](r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json) · [`DEV64` 分组敏感性与 `2×2` VQ 归因 JSON](r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json) · [`DEV64` 32 臂单因素 OAT 与 C++17 跨栈机制拆解 JSON](r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json) · [`DEV64` 同优化器 RL/跨批归因与 16 常数联合扰动 JSON](r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json) · [`DEV64` 10 异种子从零独立重训与 Wilks-64 联合扰动 JSON](r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json)。
- [论文状态](PAPER_STATUS.md)：核心程序、`397/397` SHA-256 锁定证据链、独立 C99/C++17 跨栈机制定位与单/双盲双模式严格 6.00 页 IEEE ICC / GLOBECOM `IEEEtran` 终稿均已完成闭环核验。

## 项目导航与长期目标

1. [当前研究状态](ACTIVE_RESEARCH_STATE.md)：单屏汇总当前 `v9.1` 冻结主线、证据认识论分层与现行红线（`v4..v9.1` 完整历史日志已归档至 [`docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md`](docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md)）。
2. [论文目标](THESIS_GOALS.md)：规定硕士论文长期研究职责、评价方式和证据边界。
3. [历史交付索引](CURRENT_DELIVERY.md)：按版本查阅历代实验（`v4..v9.1`、多工位基准、K-J1 与原 5G-TSN 复现）的原始协议与报告。

## 历史路线与按需查阅（已由 `v9.1` 主线演进取代，功能完整保留）

- 多工位连续作业基准：[多工位恢复说明](archive/reorganization/20261123_multistation_reference/README.md) · [连续作业结果](r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md) · [授权执行入口](tools/replay_vibration_pending_feedback.py) · [逐消息核对入口](tools/audit_vibration_pending_feedback.py)。
- 早期 5G-TSN 复现与 K-J1 无线研究：[原论文复现](reproduction/) · [K-J1 无线代码地图](r20_6g_tsn/README.md)（根目录 `run.py` 与 `requirements.txt` 完整保留早期 5G-TSN 复现与 PyTorch 迁移命令；当前 `v9.1` 主栈仅需 Python 3.10+ 标准库，无需 pip 安装）。
- [项目文献集](docs/literature/README.md) · [历史整理记录](archive/reorganization/20261103_project_cleanup/README.md)。各项实验的协议、原始凭证和结果均保存在 `r20_6g_tsn/artifacts/` 原路径。
