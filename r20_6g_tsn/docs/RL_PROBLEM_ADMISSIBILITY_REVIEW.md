# Stage 8C-4J：SLA可行域与RL学习区诊断

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7保持true，G8=false。没有policy更新、训练seed/episode、参数搜索或认证集语义访问。
本轮是事先登记的业务负载扫描，不是Prospective V3。旧V2、83场景、H/Z/Y/O、业务合同、内核及checkpoint不变。

## 定型结论

严格SLA-FNT七点存在，但**RL Learning Region未完成认证**。两确认ALW在只有worst-flow分离的其他F点。
本轮不进入8C-5，不创建Prospective V3，
不设计新actor/critic，不启动policy训练，G8=false。

|准入项|状态|
|---|---|
|Need|通过必要证据|
|Freedom|通过必要证据|
|Controllability|未通过当前准入|
|Predictability|未通过当前准入|
|Scale|未认证|

Need：完整轨迹显示结构规则有有限会话约束再分配错误；不等于已经证明RL必要。
Freedom：F/B存在当前H允许、O向量互不支配的候选。因果Effective Freedom需进一步标签。
Controllability：2个安全ALW仅一个配置，不满足跨配置重复门槛；宽框尚未识别。
Predictability：只有单配置2个稳定标签，无法外配置预测验证，不是假定现有observation无用。
Scale：F/B最多四个flow、三个同时竞争包，精确cohort控制/简单规则是否不可扩展尚无证据。
“未通过”指门槛未闭合，不是数学反证。

## 下一步只允许研究的问题

1. 先正式审查抽样框：scalar G严格排序与vector O互不支配的区别。
2. 若扩大因果调查，必须在新标签前固定抽样、CRN、续策略、原准入阈值；不按RL输赢挑case。
3. 针对有限会话暴露与SLA边界的完整因果链，比较同信息的配额/比例控制，不直接上RL。
4. 只有重复ALW、合法预测和可扩展必要性均闭合，才定型RL输入/输出/目标与安全边界。
5. 若以后设计V3，必须从完整网格固定覆盖F维持、B协调、I降级；本轮不能借发现FNT提前生成。

## 下一版RL的职责，仍为待验假设

只允许候选问题“有限业务暴露下的长期混合SLA协调”，不是重新学习短期O。
目前没有可靠训练目标，不能写Residual PPO/Terminal Value目标已成立。
现有状态包含合法M/N、Z/Y/H/O与class；是否能预测跨配置好坏仍未知。

## 第二创新点证据强度

可表述：构建异构VQ、deadline/retransmission可达性与联合服务机会组成的结构化调度引导，
在预登记可行/边界混合流工况中分析长期SLA分配及适用边界。
“利用RL学习规则难以表达的长期协调”目前仍是研究目标，不能写成已验证性能贡献。
题目保持，模型/机制/分析证据保留，不宣称新算法或VQ相对EWMA的显著优势。
