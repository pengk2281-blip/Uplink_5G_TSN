# 阶段8最后一次约束活跃验证入口

2026-10-03。本轮沿用八阶段，不另开阶段，不接入shadow。旧DOCS_EXECUTION_INDEX/MIGRATION_PROGRESS及所有G1～G7绑定文件继续只读。本页为新后继执行索引，最终结论以本轮review和结果报告为准。

## 阅读顺序

1. `STAGE8_CONSTRAINT_ACTIVE_CONTRACT.md`：训练前冻结的机制、场景、预算、主终点及停止条件。
2. `../configs/stage8_constraint_active.json`：五arm、五seed、固定24episode，禁止续预算或权重搜索。
3. `../artifacts/stage8_constraint_active/precommit.json`：Go、旧窗口统计、容量条件和冻结哈希。
4. `../artifacts/stage8_constraint_active/physical_SLA_certificate.json`：因果固定预约的物理期望SLA可行证据及H限定。
5. `../artifacts/stage8_constraint_active/training_review.json`：25次训练、相同初始化、last checkpoint和来源绑定。
6. `../artifacts/stage8_constraint_active/evaluation/review.json`、`analysis.json`：101case×25policy=2525回放；12核心case主统计，6控制和83正式分别报告。
7. `../artifacts/stage8_constraint_active/output_audit.json`：完整分母、正式环境输入、因果/整数复核、Z输入反事实。
8. `STAGE8_CONSTRAINT_ACTIVE_RESULTS.md`、`../artifacts/stage8_constraint_active/review.json`：最终技术有效性与研究增量分别判定。

## 可复核入口

```text
python -m r20_6g_tsn.verification.validate_stage8_constraint_active go-tests
python -m r20_6g_tsn.experiments.stage8_constraint_active precommit
python -m r20_6g_tsn.experiments.stage8_constraint_active train
python -m tools.replay_constraint_active_compact shard 0 4
python -m tools.replay_constraint_active_compact shard 1 4
python -m tools.replay_constraint_active_compact shard 2 4
python -m tools.replay_constraint_active_compact shard 3 4
python -m tools.replay_constraint_active_compact merge 4
python -m tools.audit_constraint_active_feasibility
python -m tools.audit_constraint_active_outputs
python -m unittest discover -s r20_6g_tsn/tests
python -m r20_6g_tsn.verification.stage6_regression
python -m r20_6g_tsn.verification.validate_stage8_constraint_active
```

`train`有一次预算锁，已完成后不能再次调用。Go证据和训练输入不可覆盖；重新跑go-tests会重写时间身份相同的文件，正式复核应优先读已绑定证据，另存测试输出。评估无抽样选择，按scenario编号模4分批，不变更任何policy输入或动作。已中断的串行评估输出由分批程序校验、复用、无损转存，没有继续训练。

## 回放证据存储

`storage_encoding=lossless_prefix_v1`：每个decision的feedback_history/service_history重复前缀改为长度引用，完整历史存在decision_history_tables。`tools.replay_constraint_active_compact.expand`可还原每个原context；真实轨迹roundtrip、非法引用和不稳定前缀测试保证无损。packet、event、action、reward、deadline和constraint settlement均保留，CPU仍独立。

身份以`active_arm`、manifest的arm及`G8-CONSTRAINT-ACTIVE-v1` checkpoint format为准；底层report的`virtual_queue=false`是继承的原物理环境标记，不表示L2-Z控制层没有债务机制。没有改写G4物理内核或其旧标签。

原标题和三层框架文件本轮不改；不把技术跑通等同于VQ增益。是否停止VQ优化及G8结果见最终报告，不由训练完成自动判定。
