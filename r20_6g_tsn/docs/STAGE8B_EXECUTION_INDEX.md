# Stage 8B执行索引与停止状态

2026-10-04。G1～G7=true，G8=false。只使用用户授权的一次新结构；原VQ-PPO路线冻结，命名为VQ-augmented PPO baselines，历史stop锁不覆盖。

| 工作 | 状态 | 证据 |
|---|---|---|
| 首先记录失败机制假设 | 完成，不认定PPO架构为唯一根因 | `VQ_NATIVE_RL_DESIGN_RATIONALE.md` |
| 唯一结构与有限预算预登记 | Candidate B；2seed×6episode；不搜索 | `STAGE8B_VQ_NATIVE_CONTRACT.md`、`configs/stage8b_vq_native.json`、`precommit.json` |
| 当前输入/可偿还性封装 | 完成；原H/Z/事件不改 | `mechanisms/vq_native.py` |
| 双head与独立梯度路径 | 完成；PPO数值工具、不称新收敛理论 | `rl_training/vq_native_runtime.py` |
| 无训练8类反事实 | 全通过 | `counterfactuals.json` |
| 新单测 | 28通过 | `tests/test_stage8b_native.py`、`mechanism_tests.json` |
| 唯一开发训练 | NEW seed42/7各6episode；旧L1/Z0加载已有同预算权重 | `development/training/NEW/seed*/last.pt`、manifest、`development_training_started.json` |
| 公平开发回放 | 12case、72次；加载复现/共同环境hash通过 | `development/evaluation_review.json` |
| 原始packet计数/动作通道审计 | 完成；1190/1636次债务反事实动作变化 | `development_analysis.json` |
| 开发判断 | **No-Go**：seed7退化，规则未改 | `development_review.json` |
| 已查看恢复诊断 | 12次；结果条件性/不一致 | `recovery_analysis.json` |
| 认证及全结构消融 | **未启动**；held-out未生成 | 不存在`held_out_dataset.json`、`freeze.json`、认证训练标记 |
| 普通/正式回归 | 各568通过 | `ordinary_tests.txt`、`formal_tests.txt` |
| 原R16及所有历史保护 | 9443文件不变，G1～G7有效 | `entry.json`、`review.json` |
| 性能/G8结论 | VQ独立性能未认证，G8=false，停止新增架构 | `STAGE8B_VQ_NATIVE_RESULTS.md`、`review.json` |

上表JSON默认位于`artifacts/stage8b_vq_native/`。本页作为后继索引，保护原`DOCS_EXECUTION_INDEX.md`、`MIGRATION_PROGRESS.md`及旧凭证，不改写其历史时点。

复核入口：`tools/finish_stage8b_native.py analyze`、`review`。`run_stage8b_native.py develop`有一次训练标记，重跑会拒绝，不用于续训。checkpoint绑定架构、合同、配置、来源及训练trace；最后checkpoint而非挑选最佳。

下一步只保留论文级整理：H实证、VQ约束/引导机制、条件性收益及负结果，题目/贡献表述与证据一致性。**不启动第三套算法、不增加训练量、不查看held-out、不将G8变true。**
