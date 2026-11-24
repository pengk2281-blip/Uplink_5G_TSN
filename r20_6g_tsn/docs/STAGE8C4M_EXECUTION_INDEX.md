# Stage 8C-4M执行索引（独立后继）

历史索引与报告不改。

- STAGE8C4M_PROTOCOL.md：先于主回放的协议。
- STAGE8C4M_INFORMATION_AND_SOURCE_REVIEW.md：依据、模型范围、权限。
- STAGE8C4M_HISTORY_PROBE_PROTOCOL.md：事后probe，不改gate。
- STAGE8C4M_RESULTS.md：29项回答及15配置表。
- STAGE8C4M_ADAPTATION_GAP_REVIEW.md：有向向量效应。
- STAGE8C4M_HISTORY_RECOVERY_REVIEW.md：历史/债务/恢复。
- STAGE8C4M_RL_ADMISSIBILITY_REVIEW.md：E4/No-Go与停止。
- artifacts/stage8c4m/entry.json、grid.json：保护与冻结。
- runs/、run_summary.json：225回放。
- analysis.json、structure_audit.json、history_probe.json：分析。
- tests.json、evidence_manifest.json、review.json：验证凭证。

复现：python -m r20_6g_tsn.research.stage8c4m.run
→ analyze → structure_audit → python -m rl_training.stage8c4m_history_probe
→ stage8c4m.test_run → report → review。
初始freeze不得重复覆盖。无policy更新，无认证语义访问，无V3，G8=false。
