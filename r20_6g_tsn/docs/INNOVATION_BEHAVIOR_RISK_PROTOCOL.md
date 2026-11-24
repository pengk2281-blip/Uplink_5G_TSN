# E6行为风险审查：执行前冻结协议

本协议执行用户批准的G8短期计划。只回答已存在的有限步margin下降是否传递为实际greedy动作及冻结teacher结构regret变化，不修复E5，不改变G8或训练准入。

## 输入、预算与停止

B4/B5/B6×seed42/7/19的最终checkpoint6，三个原teacher配置normal/joint/stress各2560记录。先重放原B0各一次；逐记录features/mask/target/weight完整恢复，动作hash、事件hash、终点指标和FLUSH一致。保存动作ID、deadline、H/h_mask/mask/critical/dominance及原region；使用已封存E5分数，不新增O目标。

原E4最后Adam向量为control，S1投影方向乘原向量范数为candidate，倍率1/.5/.25；9 baseline和54探针。临时parameter字典forward，不持久更新，不保存checkpoint。batch256，单线程float64。重放各600秒、模型任务各300秒、执行与复核分别5400秒；单次运行，无重试。失败/超时完整保留，停止后续，不扩容、不fallback。

## 指标与信息权限

部署greedy为精确最大logit，平局按deadline/packet ID。不得增加logit平局容忍。保存所有414720条探针状态行；基线另存。teacher单标签一致与最大G合法动作集合一致分别计量，G最优不等于长期系统最优。regret=G[target]-G[selected]使用Fraction；零/正regret及>1/20高regret转移精确比较。报告增加/减少/不变、mask/H及最后机会/重传保护违规。每个状态将原2996 protected pair的occurrence映射到margin下降数，另验证代表pair数组与E5-A1全部54原探针一致，tol=1e-10。

按配置、single/multiple合法动作、原critical/noncritical/region完整分层，空层率为null/N/A。交叉表为有无margin下降×有无动作改变×有无regret恶化，并报告protected与unprotected状态数。状态不视为独立重复，不提供虚假的样本显著性；不选最佳方法/seed/倍率，不汇总为学习或SLA收益。

仅原development teacher executor可读取原TB磁带用于恢复；student前向只用原数值特征和mask。G仅用于事后计分。无held-out语义读取、训练或新环境分支；不新增loss/reward/critic/architecture/VQ，不创建V3或进入8C-5。全模型内存、optimizer/value、RNG/计数及所有输入绑定前后一致。

## 复核与工程成功

执行前设计测试覆盖非法动作mask、idle、精确tie、teacher多最优、单候选、margin下降而动作不变、动作变化而regret不变、改善/恶化及零分母。独立review使用单独selection/逐行指标/聚合实现，重新计算9+54前向，不采信执行汇总；重新验证全7680元数据映射、原E2全部74根baseline选择及原E5-A1全部margin数组。

工程通过仅指完整输入、全量单元、独立复核和零违规的证据生产流程通过；若实际存在mask/H违规，记录为关键阻断，不删状态。E5两门槛false保持。科学结果无预设正向要求；所有静态改善/恶化/不变均报告。

## 创新覆盖与结项

建模正确性与新增可辨识信息分开；VQ语义/指导通道/动作响应/独立系统收益分开；RL与BC/B6分开。复用4L/4M/4N、Final-RL/Gated与E1～E5原证据，只补E6。经典公式、有限组合和机制诊断不自动认证原创性或第三独立理论创新。原4N N2_tests.json绑定例外公开；其字节不可作为关键科学主张的唯一来源。原认证曾按此前授权使用，本轮不再访问认证数值，不能称历史认证从未使用。

完成贡献矩阵、G8原文逐条检查、阻断项与正式决策选项；只生成ready_for_formal_review或blocked。限缩结项口径尚待正式审定，G8=false，未赋予训练、V3或8C-5许可。
