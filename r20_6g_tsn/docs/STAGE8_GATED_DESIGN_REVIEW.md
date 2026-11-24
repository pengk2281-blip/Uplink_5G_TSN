# Stage8C-Gated 设计审查与反例边界

本文件是冻结协议之后的审查证据，不改变协议、候选集合、门槛、预算或场景。

## 已核实的前提

此前4N student的G通过teacher CE提供软引导，硬支持为H与保守interval certificate。此前Final-RL明确记录15360窗口中2773个H multi窗口；1175个soft near-tie窗口是不同指标。因此“此前全部候选已被硬压成scalar唯一argmax”不符合实现。structured Teacher本身当然输出唯一执行动作，但不能把teacher的执行结果混同student的策略支持。

本轮全部16个development F/B配置×3条既有磁带普查，122880个UL决策中11535个H multi与11535个Pareto multi窗口，HFR=SFR=9.38720703125%。多动作支持客观存在。所选Pareto集合没有减少multi窗口数量；这不能证明学习策略能利用它获得收益。

## Pareto与债务引导

每flow独立比较X、ZΔX以及安全ClassA的−U/T、−YΔU/T²。不跨不同坐标比较数值；正缩放不改变该坐标内部顺序。由于同时保留原机会坐标且Z/Y非负，额外债务坐标是冗余的：这里的非支配过滤并没有新增一项由VQ独立产生的删除能力。

拟议student的显式VQ作用仍是冻结teacher G产生的CE策略prior；不能把冗余Pareto轴或Z/Y输入重新包装为已证明的VQ引导学习收益。该student在本分支未获训练授权、未训练。

## C1红队证据

原C1合法历史的Z为(11/5,2,2)，legacy平均合同epsilon=1/10，三候选都H合法。exact O期望服务向量如下：

|root动作|X_A|X_B|X_C|G相对idle|teacher regret|
|---|---:|---:|---:|---:|---:|
|A|.99|.99|.81|.198|.30438|
|B|.9729|.99|.981|.50238|0|
|C|.9729|.99|.981|.50238|0|

A对A流期望服务更高，B/C对C流期望服务更高，因而互不Pareto支配。A被保留；idle被支配删除。只依据Pareto不能排除原C1已知错误动作。

本分支训练前明确采用用户“结构处理必须做对部分、C1保持100%”的保守解释：保留集合中的**所有**动作应通过原C1安全检查，而非希望网络训练后碰巧避开错误动作。该冻结门槛失败，禁止训练、部署及Final Method Freeze v2。不能看到C1结果后追加按ID、gap或scalar排序的特例guard。

此结论限于本轮这个冻结候选定义与门槛，不证明一切Pareto/gated RL方法在所有网络中不可能。C1 teacher regret也是冻结有限O目标下的诊断，不等于无限时域全局最优损失。实际census始终执行原B4，动作/event/业务终点精确恢复；候选检查失败没有变成新部署伤害。

## 因果诊断边界

自由集合、长期终点差异、SLA安全一致赢家、观测可预测性与RL相对简单规则/BC的独立收益分别审查。有限根样本与三条磁带不能将未标注总体RFR认证为零；单根teacher续策略也不能代替整段gated策略自己的closed-loop验证。最终数值见STAGE8_GATED_RESULTS.md与独立前瞻/回顾性JSON。

最后分支失败后，保留此前Final-RL No-Go，停止新RL路线。后继held-out使用须另行预注册，并明确其为终端证据认证，不重新开启开发。
