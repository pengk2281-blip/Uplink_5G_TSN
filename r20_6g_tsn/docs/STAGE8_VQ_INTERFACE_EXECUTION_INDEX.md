# 阶段8最后一次有界接口验证索引

2026-10-04。G1～G7=true，G8=false。继承[已有证据闭环索引](STAGE8_EVIDENCE_CLOSURE_INDEX.md)，本轮用户显式授权一次机制接口尝试，不重写历史算法停止锁。

| 步骤 | 状态 | 证据 |
|---|---|---|
| 保护原源码/历史结果 | 9323文件快照及最终复核 | `artifacts/stage8_vq_interface/entry.json`、`review.json` |
| 完整因果链审计 | 完成：60核心回放/120历史训练episode日志 | [诊断](STAGE8_VQ_INTERFACE_DIAGNOSIS.md)、`diagnosis.json` |
| 机制/预算预登记 | 完成；只选择Z2，无映射/系数搜索 | [合同](STAGE8_VQ_INTERFACE_CONTRACT.md)、`precommit.json` |
| 因果/成本/梯度单测 | 新增22全通过 | `mechanism_tests.json` |
| 同预算有限开发 | 6训练×6episode；72回放 | `development/training_review.json`、`development/evaluation_review.json` |
| 开发Go/No-Go | **No-Go**，两seed主超额都恶化 | `development_review.json`、独立`development_analysis.json` |
| 恢复诊断 | 12已查看训练trace回放；不用于改规则 | `recovery_development/review.json` |
| 冻结/held-out认证 | **未启动**；没有生成认证结果 | 不应存在`held_out_dataset.json`/`freeze.json`/认证训练标记 |
| 常规/正式回归 | 各540通过 | `ordinary_tests.txt`、`formal_tests.txt` |
| 本轮结论 | 停止VQ独立性能搜索，保留约束建模和引导机制；G8=false | [结果](STAGE8_VQ_INTERFACE_RESULTS.md)、`review.json` |

## 下一步边界

不追加episode/seed、不换pressure函数、不重开shadow、不根据未运行认证补选有利工况。允许整理论文表格、数学适用条件、负例及限缩贡献；G8若要按完整证据与合规主张关闭，应显式处理[G8验收定义审查](G8_ACCEPTANCE_DEFINITION_REVIEW.md)，不能将No-Go改写成性能通过。

正式83场景、PPO-without-VQ、原题目及所有旧凭证均保持冻结。当前推荐方法表述：**融合重传余量感知deadline可达性与虚拟队列长期约束的RL调度框架**。H有较强正证据；Z参与长期约束目标，但没有稳定独立优势认证。
