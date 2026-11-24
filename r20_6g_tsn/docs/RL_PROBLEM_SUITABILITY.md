# 强化学习问题适用性与论证层级

2026-10-07；Stage 8C-Final-RL。以下是模型与代码支持的候选方法论证，不预设RL独立增量。

## Level 1：问题适用性成立，但不是必要性证明

`structured_rl/observer.py`的公开状态含每flow异构合同、Z、Y或显式Class B无time mask、N/M/U、watermark、接收端恢复/失期状态，以及已生成packet的deadline、ready、attempt、ACK/pending和预计到达；`baselines/base_scheduler.py`另给当前无线资源和已发布feedback/service history。状态随flow和已知packet数量变化。4N每候选27特征、均值池化27特征；参数不是完整物理状态维数，原始字段也非独立坐标。

`model/event_engine.py`中的发送、decode、feedback、重传准备、CQF等待与转发推进后续packet状态；本次服务改变剩余无线竞争、后续CQF路径和最终miss。`structured_rl/receiver.py`计量deadline和survival后的unavailability；`structured_rl/observer.py`在报告合法release之后推进Z/Y。因而即时动作、延迟反馈、后续服务以及长期合同债务耦合，符合序贯决策与信用分配的研究对象。

**公开Observation未被证明为完全充分的Markov状态。** 延迟报告采用last-reported信息和不确定time mask，不能把本模型直接声称为完全可观测MDP；固定磁带executor虽确定，policy不知道未来真值。状态组合多也不能直接证明必须用神经网络或RL。

PPO原论文说明了由环境交互样本优化策略的路线，这支持所选训练机制的来源；其机器人/Atari结果不支持本项目网络性能。[Schulman等，2017](https://arxiv.org/abs/1707.06347)。

## Level 2：学习统一映射有研究价值，实际收益尚未通过

共享candidate网络在冻结接口内对变长候选产生统一映射，合同债务提供跨flow共同语义；这使teacher近似、BC对照和闭环学习成为合理研究问题。无需按每个配置重新写网络是接口性质，不能视为泛化优势：冻结structured rule也直接读取合同和债务并统一处理配置。4N已有BC和RL在真实closed-loop上的比较，为机制/边界研究提供可复现对象；但性能NI和摊销均未通过。

模仿学习中，动作可改变后续观测分布，BC可能有累计错误；这种可能性并不专属于RL纠正。DAgger原论文用on-policy模仿处理该问题，故4N增加reward-free B6以排除“仅因自身轨迹标签获益”的解释。[Ross等，2011](https://proceedings.mlr.press/v15/ross11a.html)。本项目B6不是完整DAgger复现，理论不等于本项目已观察到闭环修复。

## 结构压缩后的职责

Z/Y描述长期异构合同债务；H用合法公开日历保护deadline/反馈/重传/CQF可达路径；O在冻结四机会、H保护EDF续策略下给联合ΔX/ΔU。O不是全局最优oracle，不能穷举未来未知arrival或所有无限时域策略。

G_struct(a)=Σ_i[Z_i ΔX_i(a)−Y_i ΔU_i(a)/T_i²]。训练teacher用G给加权CE指导，H与保守解析dominance作为不可覆盖mask；4N λ固定1→0.2，关键状态保持硬保护。O参与teacher结构化动作评估及离线审查；student在线不计算O。不能将方法链误画成student在线必须把exact O作为普通输入。

框架链：Mixed flows→Z/Y→H/O→G_struct→训练指导πθ；部署：公开物理/合同/Z/Y/H→hard mask→πθ。B3只用VQ CE，B4使用full teacher CE；B3F同输入无CE区分普通feature与显式引导。RL用自身轨迹真实回报做闭环优化，其价值必须由相对BC/B6和teacher的证据验证。

解析结构应直接使用，RL无需从探索重新发现业务合法性。H保证保护集合合法，不保证冲突packet能同时获服务、不保证资源容量可满足所有合同。O/VQ score near-tie只说明结构剩余自由度，不保证长期回报可改善。

## Level 3与Level 4边界

4N的Learning/Amortization/Closed-loop Benefit及RL independent necessity均为false。最终三路线检查只有满足预注册且排除规则/BC等效解释，才允许在相应已测试范围内写条件性RL新增价值。

不要求也不宣称Level 4。任何有限轨迹反事实不能证明“解析规则无法用统一形式表达”；足够灵活的规则/查表原则上亦可表达有限映射。可判定的是已冻结controller是否覆盖、已测BC是否等效和当前policy是否通过。

Level 1与Level 2作为研究合理性可成立；这不自动满足G8、毕业成果要求或方法优越性。是否保留RL题目必须使摘要、实验与结论承认负结果和适用边界，学位要求需另行按实际标准审查。
