# 显式VQ约束成本：来源与适用范围

2026-10-03。继承并保护上一轮447项测试及全部冻结证据；本轮新增合同不能覆盖历史结论。

| 项目 | 依据 | 分类 | 边界 |
|---|---|---|---|
| Z=[Z+M−.1N]^+ | 既有VirtualService和阶段8合同 | legacy_reused | ACK因果代理，定义及初值不改 |
| H_now/H_skip与mask | 已冻结retry_reserve及ConstraintEnvironment | legacy_reused | 不读未来TB或到达 |
| 队列累计不等式、二次drift上界 | Neely教材及作者讲义§V | literature_derived | 标准分析工具，非本课题原创定理 |
| 条件性长期miss≤epsilon | 逐步不等式累加，累计N发散且Z/累计N→0 | mathematical_derivation | 有限reset试验不证明该极限 |
| 独立cost PPO surrogate | 标准PPO reward surrogate加成本的保守上界 | research_assumption | Lyapunov-inspired sample optimization，不是CPO/精确DPP |
| V=1、cost discount1 | 未调参的单位参考、累计deadline约束 | research_assumption | 不能归为标准或最佳参数 |
| MC cost-to-go及episode均值baseline | 最小、不改网络的显式credit原型 | research_assumption | 经验baseline误差、方差与常数尾部成本零梯度限制 |
| EWMA alpha=.25、cumulative | 既有CausalHistory | legacy_reused | 与Z同标签来源，pre-batch而非after |
| 21episode×6arm×3seed | 旧数据前21，完整drain，last checkpoint | predeclared_research_protocol | 非续训旧模型、非权重搜索 |

## 主要来源

1. M. J. Neely，*Stochastic Network Optimization with Application to Communication and Queueing Systems* (2010)，及[作者讲义§V](https://ee.usc.edu/stochastic-nets/docs/newtork-optimization-notes.pdf)。支持虚拟队列、rate stability的条件关系和drift界；经典理论不自动传递给本轮有限PPO估计。
2. [Achiam等，Constrained Policy Optimization (2017)](https://arxiv.org/abs/1705.10528)。用于区分约束优化与纯reward maximization；本原型没有采用CPO算法或其约束保证。
3. [Ng/Harada/Russell，Policy Invariance Under Reward Transformations (1999)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)。用于检查“势函数shaping”与改变优化目标的差异；本轮显式cost改变目标，不宣称policy invariance。

## 已确认的前提纠正

旧L2-Z是state+bounded logit prior，不是state-only。旧C已含Z^-g scalar shaping，不将同式重命名算作新方案。新增区别限于成本独立结算、未折扣credit和单独成本surrogate，其他模型不改。

Z比EWMA/累计率有更直接的累计约束递推语义，但不能据此宣称信息论唯一性、优越性能或创新成立。固定长、无限精度、逐单包EWMA可能编码完整二元历史；已冻结precision audit的反例继续有效。

可行性必须单独审查：持续物理过载或双失败，任何调度不能达成.1目标。真实miss、ACK代理miss与代理误差分开报告。即使本轮全部代理相同，也只验证这些已冻结trace，不能宣称任意6G环境等价。
