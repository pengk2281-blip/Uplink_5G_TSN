# 最新独立后继：Stage8C-4

本索引不修改已冻结`STAGE8C_EXECUTION_INDEX.md`、3C凭证或source hash。

- 课题固定：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
- 当前：G1～G7有效，G8=false；**8C-4 development No-Go**，不进入8C-5/held-out。
- 实现：`rl_training/stage8c4_runtime.py`；三个vector values、独立GAE、分通道clipped目标、post-episode optimizer multipliers。冻结3C actor/observer/H/O不改。
- 前置合同：`STAGE8C4_TRAINING_CONTRACT.md`、`configs/stage8c4_training.json`、`artifacts/stage8c4/training_freeze.json`。
- 执行：A1/A2/A4/A5，42/7各6episode，共48episode，无预算延伸。`research/stage8c4/run_development.py`有write-once训练起始标志，不能再次运行刷结果。
- 已完成诊断：checkpoint重复性、464teacher、五类冲突、Z/Y/O同状态干预、同决策G4物理交叉。没有认证数据语义访问。
- 正式后继证据：`artifacts/stage8c4/review.json`、`evidence_manifest.json`；统计和原因见`STAGE8C4_DEVELOPMENT.md`。
- No-Go后唯一当前行动：保存证据、诊断风险；不得新架构、追加seed/episode或系数搜索。本轮题目/三层创新框架不推翻，也不宣称新RL收益已证明。

可复核：`preflight.py`用于一次性训练前冻结；`regression.py`普通discovery；`diagnose.py`事后诊断（optimizer0）；`review_development.py`资格验收（No-Go返回2）。旧初始checkpoint/算法/83正式suite和历史G1～G7源文件逐字节保护。
