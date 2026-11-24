# Stage 8C-4M：不确定性依据、术语与信息权限

## 非平稳性有研究依据，但RL必要性尚须证据

[3GPP TR 38.901 V17.0.0，§7.6.3](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/17.00.00_60/tr_138901v170000p.pdf)
明确建模空间一致性、移动性及LOS/NLOS状态变化；它支持无线传播环境会变化这一背景。
该标准并不规定本轮pTB=0.05/0.20、426.667ms切换或条件iid TB抽象。
后者是受限研究诊断假设，不是标准信道实现，也不能称6G实测分布。

[Nguyen & Modiano，Learning to Schedule in Non-Stationary Wireless Networks With Unknown Statistics](https://arxiv.org/pdf/2308.02734)
全文§II–IV将未知/变化的到达和服务统计与有限观测纳入调度，使用队列控制与滑窗统计学习。
其模型只观测被激活链路的服务，实现机制不等同于本课题HARQ/反馈/CQF/availability合同。
它说明“环境未知所以必须RL”不成立；本轮必须先给简单估计与结构控制公平机会。

[Tsanikidis & Ghaderi，Scheduling Wireless Traffic with Deadline Constraints: An Online Learning Approach](https://arxiv.org/abs/2101.04815)
讨论Markov调制的业务、deadline和信道可靠性下在线调度。
该邻近研究不能直接作为本课题新颖性认证或当前系统一定存在adaptation gap的证明。

## 合法变化与纳入范围

|变化|业务/物理解释|本轮|控制器能看见|不能看见|
|---|---|---|---|---|
|U1 TB失败概率|链路运行条件变化的抽象|0.05/0.10/0.20分段诊断|已释放ACK/NACK|隐藏真实p、未来TB、未来切换|
|U2活跃混合流|业务任务进入/退出|预登记load control|已生成packet及当前队列|尚未生成业务|
|U3会话|有限任务会话切换|预登记session control|生成/释放报告后的状态|预知会话结束/后续任务|
|U4 arrival phase|业务时钟/任务启动相位变化|预登记phase control|已发生生成与已知deadline|未来生成清单|
|U5报告延迟不确定|实现抖动可能存在|不纳入|原125μs合同|不改报告语义/事件排序|

只处理现有标量p抽象，不临时引入逐流异构信道、相关TB、CQF动态gate或未知资源模型。
它们可能是未来研究，但不在本轮bounded审查中。

## 三类模型、三个边界

1. **Physics**：原G4整数时序、CQF、HARQ、deadline及资源合法性，物理config不修改。
2. **Private generator**：在TX_START用预登记的当前regime概率锁定随机结果，在DECODE消费；后续反馈按原合同释放。
3. **Public controller belief**：C0用0.1；C2只由released ACK/NACK估计；C1额外接收真实当前p标量。

复制model并只替换p，是O概率分支的belief输入，不是替换物理协议。
O仍按当前belief推演四机会，不读取真实未来状态。C1不知道未来切换；其结果只是同结构当前信息增强对照。

## VQ、belief与RL分工

Z/Y是业务债务，不是信道概率估计；C2的window/EWMA是统计估计，不叫virtual queue。
从历史估计出p不等于需要记忆网络；必须进一步证明动作排序受p影响且存在简单控制无法闭合的剩余收益。
不能用估计MAE提高取代AG/RAG证据。

本轮uniform tape配对，而不是强制各策略最终TB布尔结果相同。
若不同动作改变实际TX所属regime，同一个uniform可产生不同成功结果，这是合法的动作—环境交互。
正式历史p=0.1结果、业务合同、checkpoint均不回写。

## 防止过度归因

当前regime已知B4不是DP全局oracle，其AG可为负。
AH只表示相对已登记简单控制的结构参考余量；AH=0不能证明所有潜在adaptive策略的数学上限为0。
若该参考本身不产生动作分离，则只能拒绝本轮Adaptive RL准入，不能宣称所有非平稳调度都不需要学习。
