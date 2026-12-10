# K-J1 无线模块与历史实验入口

> **历史存档说明**：本页仅用于查阅 2026-11-03 阶段 K-J1 模块；当前正式论文与核心实现位于 [`std_rl/`](std_rl/) 与 [`hetero_vq/`](hetero_vq/)（`v9.1 PredVQ-RL`），活跃总览见 [`../ACTIVE_RESEARCH_STATE.md`](../ACTIVE_RESEARCH_STATE.md) 与 [`../REVIEWER_GUIDE.md`](../REVIEWER_GUIDE.md)。

本页记录 2026-11-03 时的 K-J1 无线模型。该版本已有显式应用/组包时序、协议驱动新传/重传、共同因果接口、完整端到端结算和有限PPO诊断。这是在明确理想条件下的研究模型，不是完整3GPP协议栈或工业校准模型。

任务状态只从[根状态页](../ACTIVE_RESEARCH_STATE.md)进入；目标见[THESIS_GOALS.md](../THESIS_GOALS.md)，交付见[CURRENT_DELIVERY.md](../CURRENT_DELIVERY.md)。

## 当时的执行入口

- [无线补查与修复报告](artifacts/kj1_wireless_followup_audit_v2_20261103/REPORT.md)：Padding BSR格式已修复；模型适用范围、标准来源和旧结果影响见报告。新后继尚无完整业务成绩。
- [共同规则/学习入口](research/kj1_scenario_padding_bsr_v1.py)：将来授权的新比较共同绑定此入口，保留当前VQ/BC/PPO方法，显式使用修正后的无线字节语义；不自动启动新训练。
- [VQ生命周期与机会绑定配对协议](artifacts/kj1_request_opportunity_pair_v2_20261103/protocol.json)：已完成的前序实验身份、既有TRAIN0/1隔离、固定4训练/4开发评价、原判据和2400秒帽。
- [历史配对执行入口](artifacts/kj1_request_opportunity_pair_v2_20261103/run.py)与[监督脚本](artifacts/kj1_request_opportunity_pair_v2_20261103/supervise.py)：保留旧身份的复现路径，不能冒作Padding BSR后继入口；任务已停止，不能自动重启。结果以该目录`FINAL_REVIEW.json`、独立核验为准。
- [前序BC/PPO完整结果](artifacts/kj1_bc_ppo_increment_v1_20261103/REPORT.md)与[冻结BC](artifacts/kj1_bc_initialization_minimal_v1_20261103/BC_LAST.pt)：保留起点及原判定。
- [共同模型冻结清单](artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/freeze_manifest.json)：413项原始输入保持。旧随机起点8训练/6评价及其停止仍见[历史执行说明](artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/README.md)。

## 按职责阅读代码

| 职责 | 先读文件 |
|---|---|
| 业务、应用可用/组包与端点合同 | [scenario_contract_v2](research/standard_nr_kj1_scenario_contract_v2.py)、[causal_contract_v1](research/standard_nr_kj1_causal_contract_v1.py) |
| 当前Padding BSR编码后继与共同接入 | [padding_bsr_v1](research/standard_nr_kj1_padding_bsr_v1.py)、[scenario_padding_bsr_v1](research/kj1_scenario_padding_bsr_v1.py)；继承其余冻结语义 |
| HARQ与无线时序 | [explicit_timing_v3](research/standard_nr_kj1_explicit_timing_v3.py)，它仍依赖V2/V1，不能按版本号删除前身 |
| 共同公开状态、规则与完整交付 | [scenario_common_e1](research/kj1_scenario_common_e1_v1.py) |
| 动作、24维特征与学习桥接 | [learning_bridge](research/kj1_scenario_learning_bridge_v1.py) |
| 等价菜单计算与SR索引 | [efficiency_v2](research/kj1_scenario_learning_efficiency_v2.py)，经V1接入桥接 |
| 候选概率与PPO | [shared_distribution](research/standard_nr_kj1_shared_distribution_v1.py)、[shared_ppo](research/standard_nr_kj1_shared_ppo_v1.py)、[网络](research/standard_nr_kj1_rl_learner_v1.py) |
| 请求债务、期限及有效服务机会VQ后继 | [request_opportunity_vq_v2](research/kj1_request_opportunity_vq_v2.py)；保留[persistent_service_vq](research/kj1_persistent_service_vq_v1.py)作为原确认字节/年龄特征记录器及冻结前序 |

本表是阅读地图，不是可裁剪依赖清单。完整依赖和证据以冻结清单为准，其余历史模块暂未逐一认定可删除。

## 必读证据与验证

- [无线补查后继合同](artifacts/kj1_wireless_followup_audit_v2_20261103/model_contract.json)、[相关回归](artifacts/kj1_wireless_followup_audit_v2_20261103/regression1/result.json)与[前序保护核验](artifacts/kj1_wireless_followup_audit_v2_20261103/verification.json)：138项通过不等于全部旧业务结果在新模型下等价。
- [VQ失效保存证据](artifacts/kj1_bc_ppo_vq_readonly_diagnosis_20261103/analysis.json)及[公开期限核验](artifacts/kj1_bc_ppo_vq_readonly_diagnosis_20261103/public_deadline_analysis.json)：本次生命周期后继的直接依据；更早[保存轨迹定向诊断](artifacts/kj1_saved_policy_diagnosis_20261103/REPORT.md)保留。
- [VQ后继针对性测试](tests/test_kj1_request_opportunity_vq_v2.py)：因果性、原21维特征、无VQ状态/菜单/回放/更新等价及恢复。
- [学习语义及适用范围](docs/KJ1_CURRENT_LEARNING_SEMANTICS_REVIEW_20261103.md)
- [共同非学习比较](docs/KJ1_SCENARIO_COMMON_E1_V1_20261102.md)
- [效率优化与等价性](docs/KJ1_SCENARIO_LEARNING_EFFICIENCY_V2_20261103.md)
- [桥接测试](tests/test_kj1_scenario_learning_bridge_v1.py)、[语义回归](tests/test_kj1_current_learning_semantics_v1.py)、[效率V2测试](tests/test_kj1_scenario_learning_efficiency_v2.py)

测试通过不等于业务收益成立。当前理想接收、已报告需求动作域的结论不能外推到完整无线恢复问题。

## 历史材料

[旧迁移索引](docs/DOCS_EXECUTION_INDEX.md)、[旧阶段进度](docs/MIGRATION_PROGRESS.md)、[迁移准备清单](MIGRATION_R16_TO_R20.md)保留原位原文。它们的“当前”“唯一主线”和G阶段状态只对当时版本有效，不覆盖根状态页绑定的新协议。

[来源登记](docs/SOURCE_REGISTER.md)及[原始评估资料](docs/assessment_20260930/README.md)仍按所属冻结版本使用。旧migration检查不替代当前学习准入或结果判定。
