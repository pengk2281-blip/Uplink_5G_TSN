# 实验优先：冻结student与teacher指导可辨识性诊断

2026-10-07。根据用户“仍处于实验阶段，主要任务是探索并落实创新点”的最新说明开展。本轮暂停论文写作推进，先完成可执行诊断实验。

## 研究问题

已冻结的RL和BC都未达到teacher非劣。该事实没有识别失败原因：可能是student表示无法区分部分teacher标签，也可能是优化、样本或部署分布问题。本轮只检查前两类可观察现象，不能由结果直接推导RL新增价值。

本轮不是新增RL角色/架构，不改变以往No-Go；G1～G7=true、G8=false。全部历史方法、内核、Z/Y、H、O、合同、seed和checkpoint保持不变。既有最终认证不用于本轮。

## 预先固定的实验

仅读取4N静态teacher训练数据（normal/joint/stress三development配置），全部7680条记录，包括空/唯一动作窗口。对B3F/B3/B4/B5/B6、三个原seed、0/3/6全部checkpoint做45组离线forward；不选择最好checkpoint、不访问validation或认证标签，不重跑环境，不更新policy。

1. **标签合法性**：target必须在mask中；非法标签表示实现/数据问题，不能解释成策略学习难度。
2. **表示可辨识性**：逐字节精确比较float64输入和mask，记录完全相同输入而teacher target不同的组。该样本上的最低确定性point-label错误率为Σ(n_group−max_label_count)/N。该界只针对网络输入决定的target index，不含部署EDF/ID tie-break或动作价值，不是系统性能下界。
3. **候选对称性**：同一状态中，target与其他合法候选特征完全相同，则共享candidate网络对这些候选必给相同logit。记录对应teacher概率上界1/k和point-label CE下界log(k)。即使存在对称标签，也不能未经teacher regret核对就认定关键行为不可学习。
4. **冻结学习程度**：所有checkpoint逐配置、逐stratum报告teacher概率、CE、原权重CE、strict unique top1、argmax集合包含target率及tie比例。初始化所有logit为0，argmax集合覆盖可为100%；不能用这一乐观指标冒充实际部署正确率。
5. **指导梯度**：对每个checkpoint计算一次全teacher数据原加权CE梯度范数，不执行optimizer。非零表示该损失在当前参数处仍有训练信号，不证明增加预算就能解决；零也可能来自抵消或stationary point。未重建PPO梯度，不声称已诊断PPO与CE冲突。

strata：all、multi_legal、multi_legal且weight=1、multi_legal且weight=.1。weight=1同时包括critical/high-confidence，不能将其全部称为高regret状态。所有feature/mask/labels完整保持；不按诊断结果挑配置。

## 判定与限制

该实验只提供学习机制诊断，不登记新的“RL成功”阈值。标签冲突可构成有限表示歧义证据；没有冲突不证明Observation充分或跨配置可实现。CE下降说明监督目标拟合变化，不证明SLA改善。尚未拟合好也不能直接归因于训练预算不足。

需要进一步落实的创新问题：

- 结构模型是否表达了最近邻不能等价表达的反馈—重传—CQF/合同耦合；标准语义正确不是原创性认证。
- Z/Y显式指导相对于相同信息的feature-only/统计控制是否产生不可替代的行为差异；与已有4L/4N覆盖重复的实验先去重。
- 已有student是否具备学习teacher的基本可辨识性与优化信号；该检查在新训练之前完成。

新增物理/业务复杂度、不同teacher/学生接口或训练预算只能在明确科学问题及范围后另行决定；本协议不授权这些修改，也不能把已经使用的认证集作为新的验证集。

## 执行及保护

读取数值数据前，创建entry.json，绑定本协议、配置、诊断源码、teacher数据/manifest、全部45 checkpoint以及原结构源码SHA。输出写独立artifacts/innovation_readiness_diagnostic目录；原文件只读。哈希和内存policy hash在前后核对，输出包含零训练、零环境step和零held-out读取账本。toy单测检验精确冲突界与共享输入对称限制。

这是事后提出、前瞻冻结的诊断实验，不能改称原4N预注册结果。前一份论文工作建议属于暂缓建议，本文件将本轮实际目标改为实验落实。
