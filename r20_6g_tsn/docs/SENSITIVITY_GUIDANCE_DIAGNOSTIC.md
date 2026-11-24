# 曝光条件化VQ控制：唯一B6诊断规则

数学定义与限制见STAGE8C4K_SENSITIVITY_DERIVATION.md。H/observer/O/Z/Y不变；只更换债务到控制压力的映射。
原始债务没有归一化重定义。B6不是policy checkpoint，不是新VQ、RL或原创性认证。
没有使用最终session长度；q只由当前public packet与已释放watermark计算。

H(B1)、Z+H(B2)、Z/Y+H+O(B4)、margin+H(B5)原结果完全复用；新增B6同7点×3既有CRN。

| 配置 | worst改善（CRN0/1/2） | excess改善 | OT变化 | satisfied变化 |
|---|---|---|---|---|
| 4j-A1B1-aligned0-continuous | +0.31250pp / +0.31250pp / +0.00000pp | +0.00000pp / +0.00000pp / +0.00000pp | -0.10417pp / +0.00000pp / +0.00000pp | +0.00000pp / +0.00000pp / +0.00000pp |
| 4j-A0B3-aligned0-480 | +12.50000pp / +15.00000pp / +7.50000pp | +4.16667pp / +5.00000pp / +2.50000pp | +0.44118pp / +0.29412pp / -0.58824pp | +0.00000pp / +0.00000pp / +0.00000pp |
| 4j-A0B3-aligned0-640 | +8.75000pp / +7.50000pp / +8.75000pp | +2.50000pp / +2.29167pp / +2.91667pp | +0.13889pp / -0.27778pp / +0.41667pp | -33.33333pp / -33.33333pp / +0.00000pp |
| 4j-A0B3-class-separated-480 | +12.50000pp / +10.00000pp / +12.50000pp | +4.16667pp / +3.33333pp / +4.16667pp | +0.14706pp / +0.00000pp / +0.14706pp | +0.00000pp / +0.00000pp / +0.00000pp |
| 4j-A0B3-class-separated-640 | +8.75000pp / +7.50000pp / +8.75000pp | +2.60417pp / +2.50000pp / +2.91667pp | +0.13889pp / +0.00000pp / +0.13889pp | +0.00000pp / +0.00000pp / +0.00000pp |
| 4j-A1B3-class-separated-480 | +12.50000pp / +10.00000pp / +12.50000pp | +3.12500pp / +2.50000pp / +3.12500pp | -0.07576pp / +0.00000pp / -0.07576pp | +0.00000pp / +0.00000pp / +0.00000pp |
| 4j-A1B3-class-separated-640 | +7.50000pp / +8.75000pp / +8.75000pp | +1.87500pp / +2.18750pp / +2.18750pp | -0.14706pp / +0.22059pp / +0.07353pp | +0.00000pp / +0.00000pp / +0.00000pp |

稳定worst/excess改善配置：['4j-A0B3-aligned0-480', '4j-A0B3-aligned0-640', '4j-A0B3-class-separated-480', '4j-A0B3-class-separated-640', '4j-A1B3-class-separated-480', '4j-A1B3-class-separated-640']。
短会话逐flow改善：18/18。
常开flow满足→违反：2，明细：[{'scenario': '4j-A0B3-aligned0-640', 'tape': 0, 'flow': 'B0', 'short': False, 'miss_before': '31/160', 'miss_after': '13/64', 'delta_miss': '-3/320', 'satisfied_before': True, 'satisfied_after': False, 'Z_before': '29/5', 'Z_after': '44/5'}, {'scenario': '4j-A0B3-aligned0-640', 'tape': 1, 'flow': 'B1', 'short': False, 'miss_before': '31/160', 'miss_after': '33/160', 'delta_miss': '-1/80', 'satisfied_before': True, 'satisfied_after': False, 'Z_before': '21/5', 'Z_after': '41/5'}]。
不能写“改善短流而完全不损害长流”；F点常开B仍满足平均SLA，但miss通常增加，B点可能跨界。
Y/time终点、整体服务成本均独立列出，不能用均值掩盖反向结果。
本轮Y没有独立终点改善。Z的曝光调理会改变它相对Y的数值压力，当前FNT结果不能认证所有混合约束权衡都合理。

## margin+H为什么有效

在原B4自然状态中，margin动作变化归因计数：{'margin_changes': 1436, 'boundary_protection': 57, 'H_critical_interaction': 1436, 'higher_empirical_sensitivity': 377, 'switch_to_short': 360, 'switch_from_short': 0}。
在抽样因果根中，margin选择已认证安全分布改善动作比例为N/A（未确认DAW）。
这些同状态动作标签才具有单根因果含义；完整B5规则的11.25～22.5pp改善是多动作闭环效果，不能把观察标签直接相加为最终增益。
真实原因包括曝光差异、near-boundary保护和共同H约束；margin不是正确长期最优动作的充分统计量。

## 未闭合部分

B6并未稳定提高满足流比例，红队精确反例仍可使其选择降低threshold满足数的动作。
相对B5不是普遍优势，全部对照向量见analysis.json rule_comparisons；不能隐藏不利比较。
推荐Route S进行控制目标与信息合同审查，**不允许立即把B6冻结成最终算法或启动RL**。
