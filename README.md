# 面向 6G-TSN 混合流的虚拟队列引导强化学习调度研究

项目研究工业设备共用上行资源时，基站怎样利用已知的服务历史分配授权，使消息按期通过 TSN 出口到达接收端。

## 评审与复现入口（`v7.5 CERT17` 处女盲测确认 + 全链路 `310/310` SHA-256 锁）

- [外部评审指南](REVIEWER_GUIDE.md)：三分钟核查路径、新主方法 `HARQSlack_225p_VQ` 唯一处女盲测基准 `CERT17 [2832..2895]`（`Global Holm m=5: 5/5`）、旧主臂 `CERT16`（`10/12`）与开发修订集 `CONF_CLEAN64` 的严格区分及显式边界总账。
- [**6 页 IEEE ICC / GLOBECOM 正式投稿论文（`IEEEtran` `main.tex` + `main.pdf`）**](paper/icc_globecom_maintrack/README.md) · [`main.tex`](paper/icc_globecom_maintrack/main.tex) · [`main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [数值与 6 页限长自动核验](tools/verify_paper_numbers.py)。
- [**`v7.5` 底层盲测三表三图总包（锚定 `CERT17`）**](docs/figures_v7_5_icc_final/README.md) · [`v7.4` 开发修订集图包](docs/figures_v7_4_icc_final/README.md) · [`v7 CERT16` 旧主臂盲测图包](docs/figures_v7_cert16/README.md)。
- [跨平台独立复现与洁净室源码核验指南](REPRODUCE_V7.md)：零第三方 pip 依赖、源码编译 ISO C99/C++17、七代只读审计（`310/310` 锁）与 `37/37` 项单元测试。
- [论文状态](PAPER_STATUS.md)：程序、`CERT17` 盲测证据链与 6 页 IEEE ICC / GLOBECOM `IEEEtran` 论文稿均已完成收口核验。

## 从这里开始

1. [论文目标](THESIS_GOALS.md)规定自主 VQ-RL 的研究职责、评价方式和证据边界。
2. [当前研究状态](ACTIVE_RESEARCH_STATE.md)汇总当前问题、可用基准、已收住的路线和下一项待决事项。
3. [多工位基准恢复说明](archive/reorganization/20261123_multistation_reference/README.md)提供对应版本的源码、作业输入、两条无线轨迹，以及在新目录核对结果的命令。

## 按需查阅

- 多工位基准的[连续作业结果](r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md)、[授权执行入口](tools/replay_vibration_pending_feedback.py)和[逐消息核对入口](tools/audit_vibration_pending_feedback.py)。
- [原论文复现](reproduction/)、[K-J1 无线代码地图](r20_6g_tsn/README.md)与[历史交付索引](CURRENT_DELIVERY.md)。根目录的 `run.py` 保留早期复现及迁移命令。
- [项目文献集](docs/literature/README.md)和[历史整理记录](archive/reorganization/20261103_project_cleanup/README.md)。各项实验的协议、原始凭证和结果保存在 `r20_6g_tsn/artifacts/` 的原路径。
