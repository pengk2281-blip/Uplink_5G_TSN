# K-J1 窗口残差策略历史交接（2026-11-08）

> **历史存档说明**：本文件为 2026-11-08 阶段 K-J1 交接记录，已被后续 `v9.1 PredVQ-RL` 主线取代（仅保留用于历史溯源）。当前活跃状态与论文复现请查 [`ACTIVE_RESEARCH_STATE.md`](ACTIVE_RESEARCH_STATE.md) 与 [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md)。

本页记录截至 2026-11-08 的 K-J1 窗口残差策略独立确认。后续进展、运行状态和待办统一见[当前状态页](ACTIVE_RESEARCH_STATE.md)。研究目标与授权边界见[论文目标](THESIS_GOALS.md)。

E4独立确认已通过。PID 38876于北京时间11月8日03:06完成，累计441.10分钟，预算570分钟。24份业务的240条轨迹均已核验，周期保护全部满足。相对WINDOW，有VQ在相位0、1920每净增一条按期事件消息分别多预留127.13、72.69个PRB符号，两个相位都少用动态授权。公开估值资料已核查，缺现场漏期处置及净损失、忙时被挤占上行业务的价值。部署暂缓，相位1920的证据也不足以单独支持从无VQ升级。[四项部署判断与现场取数](docs/reports/KJ1_E4_RESOURCE_VALUE_20261108.md#field-valuation) · [交付结算](r20_6g_tsn/artifacts/kj1_window_residual_e4_v1_20261107/REPORT.md) · [逐轨迹核验](r20_6g_tsn/artifacts/kj1_window_residual_e4_v1_20261107/verification.json) · [机制认识](archive/reorganization/20261123_multistation_reference/ACTIVE_RESEARCH_STATE.history.md#kj1-mechanism-understanding)

前期残差价值开发包的有／无VQ动作分离，登记均值主终点通过，累计143.41／150分钟。随后的固定配方验证覆盖3份新开发业务、5个模型种子、两个相位，共66条三方评价，确认集保持封存。[开发包复核](docs/reports/KJ1_WINDOW_RESIDUAL_RESULT_REVIEW_20261106.md) · [稳定性验证登记](r20_6g_tsn/artifacts/kj1_window_residual_stability_v1_20261106/PLAN.md)

当时采用的业务是固定 K-J1 的周期控制流加一次事件突发。WINDOW基线＋行动后残差价值学习采用同信息有／无VQ对照，各轮费用独立保留。该阶段约定，预计超过 20 分钟的任务独立后台运行，报告进程号后待其退出再核验。

过去尝试的有效认识、被替代的解释及证据入口见[历史实验辨证整理](docs/reports/KJ1_EXPERIMENT_LESSONS_REVIEW_20261106.md)。WINDOW已有小幅交付收益；独立VQ增量仍须按适用协议判断，不能混用旧模型或异场景结果。

原UWiCORE交接和全部历史启动说明已原字节保存于[历史交接快照](archive/reorganization/20261106_history_synthesis/HANDOFF.before.md)。[UWiCORE来源报告](r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106/REPORT.md)的结论适用于当时登记的迁移假设。快照相对链接按原项目根目录解释；原始证据、停止、费用及确认封存保持。
