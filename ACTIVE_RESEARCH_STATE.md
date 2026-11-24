# 当前研究状态

<!-- one_screen_progress:start -->
更新于 2026-11-24。

**当前问题。** 在工业混合上行中，只使用定案前的请求、授权和反馈，能否在原有逐流交付不退化的条件下减少无线资源？论文主调度方法限定为 RL，具体算法和状态表示开放；规则和规划保留作参照或辅助。尚未确立 RL 或 VQ 的核心收益。[论文目标与评价边界](THESIS_GOALS.md#core-claims)

**最新完成与裁定。** 用户授权的 v6 已完成并收束，科学运行与登记核验 153.86 分钟，低于四小时上限。固定业务、容量、期限、门表、波形优先和 5 ms 调度，比较同样动态补风险的原 PPO，与跨流投影、逐身份经验接受方法；两初始化、两无线、各四次更新，完整回放及成本核验完成。两组均未通过扩大条件，不追加本版训练；没有放宽保护，也没有把回退当成功。[v6 报告](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/REPORT.md) · [事前协议](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/PROTOCOL.md) · [完成与停止](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/closeout.json)

**真实学习与回退已分开。** 新方法起点 73 四次更新均拒绝，权重和完整授权与示范相同；起点 137 接受两次真实更新，完整作业相对自身示范救回/挤掉为 4/0、4/1，少占 72396/70680 PRB·符号、少发 418/448 笔授权。相对同风险覆盖的原 PPO，137 为 3/0、3/1，但 73 更差。不能由单起点局部改善宣称稳定增益，也没有做 VQ 消融。[配对得失](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/learning_pairs.json) · [实际授权变化](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/behavior_change.json)

**保护与整体成本仍未达标。** 相对共同强规则，原 PPO 两起点新增受保护失期分别为 50/56、9/7；新方法为 55/60、6/6。最终学习策略的车辆周期更新、波形、生产统计和上料消息均按期，但部分工位和车辆短报告受损。137 新方法省约 0.01364%/0.01301% 数据面积，却多发 4962/5008 笔授权，CCE、有效请求和反馈也增加。四条件平均资源节省仅为每分钟 0.01605 个满宽授权当量，未达登记的 1。[全段逐流与资源](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/full_summary.json) · [逐消息](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/changed_messages.csv)

**本轮明确的限制。** 新方法能拦住若干有害提议，但局部风险估计通过，连续运行仍可能损害具体消息；已进入训练的风险也出现这一现象。137 的前 18000 s 接受记录在完整回放中完全重现，之后却新损害一条示范原本按期的短上报，发生于约 35220 s。已接受的两次提议都未被梯度投影改变方向，不能单独宣称投影有效。问题已具体到局部平均风险、确定执行的逐身份保护和新时段风险之间的差距，尚未证明唯一主因。[机制记录](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/mechanism.json) · [后段与前史一致性](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/later_period.json)

**核验与后续边界。** 128 份训练标签、选窗、接受判定、采样概率、输入哈希和资源守恒均核对；首轮两方法的原 PPO 提议也相同。评价入口重复导入导致的路径错误已通过独立评价入口恢复，未重训或重置预算。全部数据仍属已研究的开发来源。若另行设计方法，须说明怎样产生合格新策略，单纯扩大拒绝范围或重复加训不足以构成下一轮依据。[核验](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/audit.json) · [实际学习成本](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/costs.json) · [评价恢复记录](r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124/evaluation_recovery.json)

**前版证据保留。** v5 风险覆盖与经验回放比较、v4 逐流修正、v3 价值参数分离均按原判据保持结论与停止，不因 v6 改判；详细结果回原报告读取。[v5](r20_6g_tsn/artifacts/multistation_risk_replay_v5_20261124/REPORT.md) · [v4](r20_6g_tsn/artifacts/multistation_flow_risk_v4_20261123/REPORT.md) · [v3](r20_6g_tsn/artifacts/multistation_value_update_v3_20261123/REPORT.md)

**可用基准。** 原等反馈规则在约 19 小时作业的两条无线下，相对统计时窗排表少用 1.46%／1.45% 数据面积，双端及时上报仍为 89756／89757 次（各 89758 次）；共同最小频宽算术保持消息身份和信令次数，再省 0.5413%／0.5424%。这些都是规则收益，不能记到新 RL 方法名下。[原规则](r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md) · [共同算术](r20_6g_tsn/artifacts/multistation_service_action_rl_v2_20261123/REPORT.md)

<a id="kj1-h10-history-review"></a>
<a id="kj1-mechanism-understanding"></a>

**历史边界。** K-J1 保留作方法基准，已测配置的周期让位、首传选人和跨失败率泛化路线维持收束；窗口残差策略独立确认按原协议单列。多工位各旧版停止和冻结结果不因本轮改判。[历次交付](CURRENT_DELIVERY.md) · [完整历史记录](archive/reorganization/20261123_multistation_reference/ACTIVE_RESEARCH_STATE.history.md)
<!-- one_screen_progress:end -->
