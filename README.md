# 面向 6G-TSN 混合流的虚拟队列引导强化学习调度研究

项目研究工业设备共用上行资源时，基站怎样利用已知的服务历史分配授权，使消息按期通过 TSN 出口到达接收端。

## 从这里开始

1. [论文目标](THESIS_GOALS.md)规定自主 VQ-RL 的研究职责、评价方式和证据边界。
2. [当前研究状态](ACTIVE_RESEARCH_STATE.md)汇总当前问题、可用基准、已收住的路线和下一项待决事项。
3. [多工位基准恢复说明](archive/reorganization/20261123_multistation_reference/README.md)提供对应版本的源码、作业输入、两条无线轨迹，以及在新目录核对结果的命令。

## 按需查阅

- 多工位基准的[连续作业结果](r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md)、[授权执行入口](tools/replay_vibration_pending_feedback.py)和[逐消息核对入口](tools/audit_vibration_pending_feedback.py)。
- [原论文复现](reproduction/)、[K-J1 无线代码地图](r20_6g_tsn/README.md)与[历史交付索引](CURRENT_DELIVERY.md)。根目录的 `run.py` 保留早期复现及迁移命令。
- [项目文献集](docs/literature/README.md)和[历史整理记录](archive/reorganization/20261103_project_cleanup/README.md)。各项实验的协议、原始凭证和结果保存在 `r20_6g_tsn/artifacts/` 的原路径。
