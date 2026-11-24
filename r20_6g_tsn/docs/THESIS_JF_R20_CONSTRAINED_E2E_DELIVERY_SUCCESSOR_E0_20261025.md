# Joint Flow式受约束端到端交付目标E0后继

日期：2026-10-25  
判定：`PASS_E0_SOURCE_ALIGNED_CONSTRAINED_E2E_OBJECTIVE__CURRENT_MPC_REMAINS_FAILED__AUTHORIZE_ONLY_PROSPECTIVE_NO_TRAINING_ACTION_VALUE_BOUND`

## 1. 本轮回答的问题

本轮检查能否继承Joint Flow原文“长期最大化deadline内成功送达流数”的目标，并把它适配到Rel-20/6GR海量事件接入、A0/A1/B0/B1周期流、E2事件流和完整ACK—网关—严格CQF终点。

本轮只读取已释放的信道感知profile正式Stage 1结果，未新增业务重放、控制器评价或训练。旧Stage 1的停止结论保持，不用目标改写追认成功。

## 2. 原文依据与必要适配

Joint Flow原文式(14)—(17)把一条流是否在deadline内完成端到端传输记为`delta_m`，长期目标为成功流数期望之和，每子帧奖励为成功流数。该来源支持“完整端到端按期交付数”作为主目标，不支持把24.02%框架收益转记为PPO相对强规则或规划的增益。

原文没有本项目新增的周期混合流逐类服务责任。若直接最大化无约束总数，高频或容易完成的类别可能掩盖少数关键类别损害。因此后继问题定义为：

\[
\max_\pi\liminf_{T\to\infty}\frac1T
\mathbb E\left[\sum_{t=1}^{T}\sum_c D_c(t)\right],
\qquad R_c(\pi)\ge\rho_c,\ \forall c.
\]

`D_c(t)`只统计经过无线ACK、网关进入和严格CQF后不晚于自身deadline的完整消息；所有生成消息只计一次。未报告事件身份和实现人口不得进入在线状态，但仍进入离线全生成分母。VQ的候选职责是表达逐类服务欠账，防止总交付优化长期牺牲某类业务；RL只在无训练动作价值和VQ条件增量成立后考虑。

## 3. 已释放结果的Joint Flow式复算

五类业务均按完整生成分母合并。MPC与固定动作逐带拥有相同消息数、接入尝试、数据尝试和SRS实体集合。

|场景|方法|按期交付|全部生成|总及时率|
|---|---|---:|---:|---:|
|Beta四带|短belief MPC|13,345|46,000|0.290109|
|Beta四带|冻结固定动作|16,255|46,000|0.353370|
|Poisson两带|短belief MPC|8,136|22,763|0.357422|
|Poisson两带|冻结固定动作|9,888|22,763|0.434389|

MPC在Beta少交付2,910条、总及时率下降0.063261；在Poisson少交付1,752条、总及时率下降0.076967。因此Joint Flow式复算没有翻转父实验，反而确认当前登记MPC连无约束总交付数也未优于固定动作。

周期流改善和E2恶化仍说明动作产生真实业务取舍，但不证明可部署自适应、VQ或RL能取得净增益。当前运行器没有持久化逐epoch动作序列，不能从已释放结果精确归因每个profile选择频率。

## 4. 合同可行性边界

当前压力切片中，冻结固定动作的周期及时率约为40%—70%，不能冒充工业安全SLA。数值后继必须在业务访问前二选一并明确标签：

1. 取得独立来源支持且在当前容量域可行的绝对`rho_c`；或
2. 使用开发集冻结Pareto锚点，登记`rho_c=max(0,R_anchor,c-0.001)`，但只称为比较性no-harm，不称为安全认证。

不得因结果不利而切换E1紧急停止、E5液位告警、deadline、信道或资源点。

## 5. 唯一下一门

只允许前瞻建立一次“目标一致、无训练的动作价值上界/探针”，并在访问新业务数据前完成：

- 全新且与已释放数据带不相交的开发/探针namespace；
- 端到端总交付目标、逐类合同、固定资源和因果权限；
- 最强固定Pareto锚点、目标一致CE/OLLA和预算匹配短规划；
- 效应量、置信度、逐类保护、墙钟和停止条件；
- 持久化每个已应用动作及其所依据的公开状态。

该门通过只授权匹配无VQ与VQ的无训练比较；失败则在学习和RL之前停止。当前不授权新业务重放、VQ控制器评价或训练。

## 6. 复现入口

- E0合同：`r20_6g_tsn/configs/jf_r20_constrained_e2e_delivery_successor_e0_v1.json`
- 只读复算：`r20_6g_tsn/research/jf_r20_constrained_e2e_delivery_successor_e0_v1.py`
- 测试：`r20_6g_tsn/tests/test_jf_r20_constrained_e2e_delivery_successor_e0_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_constrained_e2e_delivery_successor_e0_v1/results.json`

