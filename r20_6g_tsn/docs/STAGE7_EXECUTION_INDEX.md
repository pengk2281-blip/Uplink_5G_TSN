# 当前阶段7执行索引

2026-10-02。原八阶段与门槛不改。历史DOCS_EXECUTION_INDEX.md、MIGRATION_PROGRESS.md、Stage4～6报告受旧凭证保护，保留当时字节；**当前执行状态先读本索引与STAGE7_MIGRATION_PROGRESS.md，再读历史记录**。

1. 阶段定义：原分阶段方案的“阶段7迁移模型与baseline验证”；Stage8才创新。
2. 当前正式状态：`docs/execution_20260930/stage_status.json`，实际认证由`check_migration.assess_readiness()`检查哈希，不由本文文字决定。
3. Stage7报告：`STAGE7_MIGRATION_VALIDATION.md`。
4. 固定配置/轨迹：`configs/stage7_experiment.json`、`scenarios/stage7_evaluation.json`；创建命令`python -m r20_6g_tsn.experiments.stage7_suite`，已有文件不同则拒绝覆盖。
5. 共同回放：`python -m r20_6g_tsn.experiments.run_stage7`，83场景×5标签，每份执行两次；`artifacts/stage7/evaluation/review.json`及replays。
6. 最小多seed稳定性：`python -m r20_6g_tsn.experiments.stage7_stability`；只补seed19及repeat，保留Stage6产物，不增加训练次数来解释论文歧义。
7. 常规测试：`python -m unittest discover -s r20_6g_tsn/tests -v`；无需特殊fixture runner。pytest若安装，G7也运行它。
8. 正式G7：`python -m r20_6g_tsn.verification.validate_stage7 --write-evidence`；通过才写G7=true，失败返回2。原G1～G6模型重新检查，原凭证保留，测试文件后继版本由`artifacts/stage7/recertification/`显式认证。
9. 冻结基线：`artifacts/stage7/baseline_freeze.json`，`verification/stage7_freeze.py::verify_freeze()`；严格G7实时认证`verification/stage7_readiness.py::verified_stage7()`同时检查通用凭证与外层数值代码，Stage8不能静默改变without-VQ或评估集。
10. 历史保护：`artifacts/stage7/entry/manifest.json`、`test_fixture_revision.json`、`protection_review.json`。两项当前测试/证据修订与历史字节不变分开报告。

本轮不进入Stage8。G7凭证有效后，其技术前置满足；后续须保持同一trace、PPO合同和FDRS限制，并明确登记创新分支差异。
