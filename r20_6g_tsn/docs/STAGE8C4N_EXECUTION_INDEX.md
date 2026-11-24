# Stage 8C-4N执行索引

独立后继；历史正式索引与凭证不回写。

- STAGE8C4N_PROTOCOL.md / configs/stage8c4n.json：训练前冻结设计。
- STAGE8C4N_RESULTS.md：35项回答、各配置与各方法结果。
- artifacts/stage8c4n/entry.json / N1_tests.json / N1_review.json：N1及历史保护。
- teacher/、teacher_data.pt、teacher_dataset_manifest.json：共享teacher数据。
- B1/B2/B3F/B3/B4/B5/B6各seed目录：训练与0/3/6checkpoint、eval、complete。
- benchmark.json / analysis.json：计算成本、结构和闭环审查、注册门槛。
- C1_original_contract_check.json：保留原helper诊断后的原合同/历史身份修正，无策略更新。
- learning_curves.png / training_debt.png：静态科学图，数字以analysis为准。
- N2_tests.json / review.json / evidence_manifest.json：验收证据。
- engineering_import_repair/：首轮依赖隔离失败、原源码、import-only修复和数值证据不变审计。

复现顺序：test_design → common.freeze（禁止重复覆盖）→ preflight
→ run（固定预算，唯一目录）→ benchmark → analyze → report → plots
→ test_evidence → review。已有完整run不能重复追加训练。

N2不是重新搜索RL性能增量；G8=false，held-out封存，不进8C-5，不建V3。
