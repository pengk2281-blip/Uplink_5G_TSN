# 逐epoch重复多CG闭环E1 v1实现预检结果

日期：2026-10-24  
结论：`PASS_RECURRENT_CAUSAL_IMPLEMENTATION_PREFLIGHT__FORMAL_E1_LOCKED`

## 1. 已实现内容

- 条件接收机包络共10个单元：`p_det=1,Q=28`四个`G—s`因子对，`p_det=0.75,Q=40`六个因子对；
- 每个单元独立建立最多14个固定总量联合动作，逐动作保持`sum(q_cb)=G,sum(q_data)=28`并满足逐窗PRB-symbol账本；
- CB碰撞键为“物理机会×DMRS选择”，选择数影响碰撞但不重复消耗无线PRB-symbol；
- 每个epoch形成公开观测、应用上一epoch已承诺动作，并为下一epoch选择新动作；
- Poisson-10及有限人口Beta(3,4)生成器、分别事件类、周期流、数据ACK和严格CQF完整终点已经接入；
- 正式执行入口由机器合同锁定，训练、评价集和确认集访问均为0。

实现见 [jf_r20_recurrent_multi_cg_e1_v1.py](../research/jf_r20_recurrent_multi_cg_e1_v1.py)，测试见 [test_jf_r20_recurrent_multi_cg_e1_v1.py](../tests/test_jf_r20_recurrent_multi_cg_e1_v1.py)。

## 2. 技术预检

缩小预检只使用：

- 两个代表单元：`Q28/G4/s7/p_det=1`与`Q40/G4/s10/p_det=0.75`；
- Poisson-10、E2事件、4个到达epoch＋2个排空epoch、1条技术带；
- 常量、公开反馈及VQ反馈三个接口控制器。

共6次运行均通过：

- 每次产生6条epoch决策记录；
- 对全部相邻epoch，`t`选择的动作严格等于`t+1`应用的动作；
- 每单元动作始终保持固定`G,s,Q`及28个数据机会；
- 公开观测不包含真实未报告人口或未来结果；
- Beta生成器在1000个epoch中精确保留10,000总人口；
- 5项针对性测试全部通过，预检墙钟约0.064秒。

机器结果见 [preflight.json](../artifacts/jf_r20_recurrent_multi_cg_e1_v1/preflight.json)。

## 3. 不能主张什么

预检输出中的完整及时数仅用于确认状态机贯通。常量动作是技术索引0，尚未由开发集优化；公开反馈与VQ反馈也只是接口夹具，尚不是冻结强基线。因此这些数值不能比较方法优劣，不能证明自适应价值或VQ增量，更不涉及学习和RL。

跨条件单元也不能横向排名算法：不同`G`有不同无线成本，不同`Q`有不同接收机假设数；包络只说明结论在哪些条件下成立。

## 4. 正式E1前剩余工作

1. 实现并独立核对优化常量静态、Beta相位感知静态、EWMA/MLE、Bayes估计、匹配无VQ/VQ-MaxWeight和短belief MPC；
2. 只把公开信息上界和全状态未来oracle作为诊断，不给部署方法额外信息；
3. 目标盲测量1000＋排空epoch的单次成本，随后冻结开发划分、样本数、效应门、置信度、墙钟与停止条件；
4. 完成后再显式解锁正式无训练E1。只有自适应与VQ顺序门通过，才讨论学习器和RL。

当前不授权把`formal_execution_authorized`改为`true`，也不授权训练。
