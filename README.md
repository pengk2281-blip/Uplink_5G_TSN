# 面向 6G-TSN 混合流的虚拟队列引导强化学习调度研究

项目研究工业设备共用上行资源时，基站怎样利用已知的契约与服务历史分配授权，使周期保护流与异步事件流按期通过 IEEE 802.1Qbv TSN 出口到达接收端。

## 评审与复现入口（`v9.1 PredVQ-RL` 双盲集 `CERT19` + `REP20` + 适配集中式 `Lyap-CPPO-PID` + 双盲集 10 异种子从零独立重训 + 全链路 `392/392` SHA-256 锁）

- [外部评审指南](REVIEWER_GUIDE.md)：三分钟一键核查路径、无应用类别标签（`contract-only`）且 `0.00%` 运行时改写的主方法 `PredVQ-RL`（`255` 有效学习参数）在主盲测集 `CERT19 [3000..3103]`（`Global Holm m=6: 6/6`）、零改动异回合复现集 `REP20 [4000..4103]`（`Global Holm m=5: 5/5`）、同控制面适配集中式约束强化学习基线 `Lyap-CPPO-PID`（参照 Bi et al. 2021 + Stooke et al. 2020，`293` 有效参数，`0.00%` 改写，较其更强末轮检查点 `FinalIter` 削减压力失败 `47%–48%`［同规则选模口径 `67%–68%`］，`0/288` 6 策略 C++17 零失配）、`11×6`（5 基线 `11×5`）边界台账（针对非前代/非 B&B 对照基线，不含 `Predecessor` 与 `1-Batch B&B`，`+1 pp` SLA / `+0.25 pp` Async 容差：预注册 `>=95%` SLA 口径 `64/66`［5 基线 `54/55`］未输，非退化 SLA `[>= ref - 0.10 pp]` 开发后诊断台账 `0/66`［`0/55`］诊断性失利）及 `DEV64` 同优化器线性/跨批归因消融、10 异种子乱序从零独立重训、16 常数逐个 OAT + Wilks-95% 64 次同时随机 `±20%` 联合敏感性与跨栈机制归因上的完整核验总账。
- [**6.00 页 IEEE ICC / GLOBECOM 正式投稿论文（`IEEEtran` `main.tex` + `main.pdf`）**](paper/icc_globecom_maintrack/README.md) · [`main.tex`](paper/icc_globecom_maintrack/main.tex) · [`main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [数值溯源、字体嵌入与严格 6 页自动核验](tools/verify_paper_numbers.py) · [`v9.1` 七门禁溯源核验](tools/verify_paper_numbers_v9_1.py) · [双盲零泄漏 17 命令洁净室原生编译可运行复现包构建器](tools/build_anonymous_artifact.py)。
- [**`v9.1` 双盲集、集中式 RL 对照与 `DEV64` 归因锁定产物**](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`CERT19` 汇总 JSON](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) · [`REP20` 复现汇总 JSON](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) · [`Lyap-CPPO-PID` 双盲集汇总 JSON](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) · [双盲集 10 异种子独立重训只读汇总 JSON](r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json) · [`DEV64` 分组敏感性与 `2×2` VQ 归因 JSON](r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json) · [`DEV64` 32 臂单因素 OAT 与 C++17 跨栈机制拆解 JSON](r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json) · [`DEV64` 同优化器 RL/跨批归因与 16 常数联合扰动 JSON](r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json) · [`DEV64` 10 异种子从零独立重训与 Wilks-64 联合扰动 JSON](r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json)。
- [论文状态](PAPER_STATUS.md)：核心程序、`392/392` SHA-256 锁定证据链、独立 C99/C++17 跨栈机制定位与单/双盲双模式严格 6.00 页 IEEE ICC / GLOBECOM `IEEEtran` 终稿均已完成闭环核验。

## 从这里开始

1. [论文目标](THESIS_GOALS.md)规定自主 VQ-RL 的研究职责、评价方式和证据边界。
2. [当前研究状态](ACTIVE_RESEARCH_STATE.md)汇总当前问题、可用基准、已收住的路线和下一项待决事项。
3. [多工位基准恢复说明](archive/reorganization/20261123_multistation_reference/README.md)提供对应版本的源码、作业输入、两条无线轨迹，以及在新目录核对结果的命令。

## 按需查阅

- 多工位基准的[连续作业结果](r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md)、[授权执行入口](tools/replay_vibration_pending_feedback.py)和[逐消息核对入口](tools/audit_vibration_pending_feedback.py)。
- [原论文复现](reproduction/)、[K-J1 无线代码地图](r20_6g_tsn/README.md)与[历史交付索引](CURRENT_DELIVERY.md)。根目录的 `run.py` 保留早期复现及迁移命令。
- [项目文献集](docs/literature/README.md)和[历史整理记录](archive/reorganization/20261103_project_cleanup/README.md)。各项实验的协议、原始凭证和结果保存在 `r20_6g_tsn/artifacts/` 的原路径。
