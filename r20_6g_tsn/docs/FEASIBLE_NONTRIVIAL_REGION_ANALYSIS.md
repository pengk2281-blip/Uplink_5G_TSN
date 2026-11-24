# Stage 8C-4J：SLA可行域与RL学习区诊断

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7保持true，G8=false。没有policy更新、训练seed/episode、参数搜索或认证集语义访问。
本轮是事先登记的业务负载扫描，不是Prospective V3。旧V2、83场景、H/Z/Y/O、业务合同、内核及checkpoint不变。

## 结论

**Interior Feasible存在；FNT存在；完整RL Learning Region尚未认证。**
10个点满足预登记终点分离判据（6F+4B）。进一步按用户“错误调度可能违反SLA”定义审查，
**严格SLA-FNT为7点（3F+4B）**；其余三个F点只认证worst-flow终点可分离。
分类、抽样、回放和原门槛不改，额外区分概念强度，不把性能差别冒称SLA可行/不可行差别。
F/B的16个点跑五个冻结规则×三诊断CRN=240次；35个I各跑B4第0序列=35次。
主回放275次；固定released-margin+H补充48次；无训练。

FNT依据：自然多H候选，某一对规则三CRN均出现SLA跨界或worst/excess≥0.5pp差异，
且按期损失≤1pp。三序列方向一致是有限开发证据，**不等于显著性/认证**。

|配置|区域|自然多H窗口|稳定分离|
|---|---|---:|---|
|4j-A0B2-aligned0-continuous|F|342|H→Z+H方向稳定的worst-flow改善|
|4j-A0B2-class-separated-continuous|F|350|H→Z+H方向稳定的worst-flow改善|
|4j-A1B1-aligned0-continuous|B|352|H→Z+H方向稳定的worst-flow改善|
|4j-A1B2-class-separated-continuous|F|353|H→Z+H方向稳定的worst-flow改善|
|4j-A0B3-aligned0-480|F|392|H→Z+H方向稳定的worst-flow改善|
|4j-A0B3-aligned0-640|B|430|H→Z+H方向稳定的worst-flow改善|
|4j-A0B3-class-separated-480|F|391|H→Z+H方向稳定的worst-flow改善|
|4j-A0B3-class-separated-640|B|425|H→Z+H方向稳定的worst-flow改善|
|4j-A1B3-class-separated-480|F|394|H→Z+H方向稳定的worst-flow改善|
|4j-A1B3-class-separated-640|B|424|H→Z+H方向稳定的worst-flow改善|

严格F点为两常开B+160ms短B的两个可用相位，以及其错峰叠加一A的点。
解析反例：每个活跃cohort两UL，随机均衡选择两个不同B，平均每B有效服务.6。
短B的期望miss=.4>epsilon=.2；常开B有280个背景cohort，最终miss=.1375。
合法替代控制在40个活跃cohort总是选择短B与轮换的一个常开B，每B服务(.45,.45,.9)，
最终miss=(.15625,.15625,.1)，全部满足。均只按当前生成包和预设随机选择发送，不读取未来TB。
320ms短会话的边界构造使用因果pair-mixture期望服务(.5,.5,.8)，最终三个miss均.2。
A1B1同相位的合法B-first使A miss=.19>.1，而A-first满足原见证。
精确因果树顶点、有理混合及计算见fnt_definition_review.json。

## VQ及O的分项作用

- H→Z+H：10个FNT配置有一致worst-flow改善；说明历史债务规则在这些可行/边界点有分配价值。
  不证明VQ优于EWMA/cumulative，更不证明RL独立性能。
- Z+H→Z/Y+H：F/B三CRN的终点全部相同，没有Y独立增量证据。
  Y有业务语义，但在该网格可满足点，A通常不与多个B争同一机会，或尚无安全可用的Y冲突窗口。
- Z/Y+H→Z/Y+H+O：F/B终点全部相同；第0序列F有14次动作变化，B为0，不能当成性能增量。
  I有较多O动作变化，但SLA不可行，不能用于主性能证明。

## 无算法空间的F点

单B、单A以及完全错峰的一A一B等点，冻结规则终点相同。
这些是F，不能据此要求RL获得增量。两B竞争则可行但规则worst-flow有差异。

## 解释边界

分类是在期望目标下存在因果见证；规则结果是三条随机实现。
某次F轨迹availability超限不反证期望F，三次满足也不构成期望availability认证。
短会话的最终失期比例与无限常开流长期平均比例不是同一统计范围，结果必须按scope区分。
