# Stage 8C-4L 最近邻控制语义审查

核查日期2026-10-06。只依赖原论文/作者站点/标准；不从算法名字推断新颖性。下列审查是已检索范围的最近邻比较，不是全领域穷尽证明。

| 近邻与原文 | 已覆盖的数学/控制意义 | 本项目区别与风险 |
|---|---|---|
| [Hou & Kumar 2009, Scheduling Heterogeneous Real-Time Traffic](https://arxiv.org/pdf/0908.0587)，§IV–IX，尤其Algorithm2 | 以需求与已实现timely delivery之差建立debt；按债务和当前channel联合决策，处理不同deadline。weighted-delivery debt含可靠性缩放 | **高重合风险**：债务×服务机会、异质deadline或weighted debt本身不能算新。本项目需区别具体反馈—准备—HARQ—CQF整数路径、迟延报告与有限session比例几何；本文没有提供本项目相同的CQF/availability合同，但这不证明本项目完整机制原创 |
| [Kasparick & Wunder 2012, Wireless Network Design Under Service Constraints](https://arxiv.org/pdf/1208.2972)，§III–V | h/μ-MaxWeight从成本梯度形成scheduling field，允许业务特定非线性成本和权重归一化 | **高重合风险**：从目标梯度/正部成本导出优先级属于已知范式。其L1归一化与本轮曝光分母不同，但“不同归一化”不能自动成为新方法；其稳定性条件不能转用于P2 |
| [Destounis et al. 2018, Scheduling URLLC Users with Reliable Latency Guarantees](https://paschos.net/docs/C53.pdf)，§II–III、§V | 可靠时延用deadline内完整帧成功频率定义；跨帧动态SLA权重与帧内有限时域MDP分层，联合可行区/time sharing明确 | **最邻近、高风险**：长期SLA debt＋短期随机服务规划已覆盖。本文的分片/码率/帧模型与本项目固定PDU、receiver time-availability/CQF不同；本轮不能宣称首次双时间尺度、finite-horizon SLA或联合机会控制 |
| [Neely network optimization notes](https://ee.usc.edu/stochastic-nets/docs/network-optimization-notes.pdf)，virtual queues、renewal/time-average部分 | 经典递推维护长期约束；随机策略的共同convex可实现集合；ratio of expectations与expectation of ratio须区分 | Z/Y递推、均值联合集合、长期约束充分条件属于经典基础。本轮有限确定曝光比率及反射债务vs净债务的区分是本项目审计结果，不是新VQ定理 |
| [Bi et al., LyDROO](https://arxiv.org/html/2010.01370)，§III–IV | Lyapunov将长期队列/功率约束转为每帧优化，再以DRL降低组合优化成本；无需未来随机真值 | **高风险**：VQ+RL、model guidance、学习摊销本身已有。领域为MEC，不是相同无线—TSN合同；本项目尚无合格RL残差，不能以可能组合补齐方法证据 |
| [Silver et al. 2018, Residual Policy Learning](https://arxiv.org/abs/1812.06298)；[Johannink et al. 2018, Residual RL for Robot Control](https://arxiv.org/abs/1812.03201) | 在已有控制器上学习剩余控制部分 | Residual/gated/model-guided RL概念不能算首次。本项目若要采用，须先得到跨FNT重复、因果可控、当前信息可预测的长期残差；本轮未把这两篇的机器人性能转引为网络性能 |
| [Tsanikidis & Ghaderi, Randomized Scheduling of Real-Time Traffic over Fading Channels](https://arxiv.org/abs/2101.04815) | 未知随机arrival/deadline/channel下比较MaxWeight及随机调度效率 | 标明deadline随机调度和MaxWeight效率已有体系；本项目CRN有限磁带标签不是这种效率定理，也不能泛化为任意随机业务保证 |

## 检索覆盖与未闭合项

本轮检索normalized MaxWeight、weighted deficit、debt-based、finite-horizon SLA/ratio、contract/session-aware、Lyapunov/VQ-guided RL、queue-aware、opportunity-aware及residual/model-guided RL。session-aware检索还会返回云业务admission/响应时间控制，它们不能凭标题视作同一packet-ratio递推；当前未得到一个与P2全部字段及控制律完全一致的最邻近原文。**未找到完全同式不等于没有先例**。

当前可说的潜在差异：在已冻结的R20整数事件研究模型中，把异构经典Z/Y、释放报告曝光、deadline/HARQ/CQF联合机会与比例超额投影逐项对应；证明其与raw drift、threshold终点和unknown session recoverability的区别。新规则是否构成方法创新还受实证No-Go约束。不能写“首次VQ/normalized debt/margin/VQ+RL/structured policy/residual RL”。

最近邻条款判定：**基础构件高度已知，具体组合的完整原创性尚未认证**。没有把文献检索不足当成Route S通过凭证；即使没有完全覆盖，也仍须通过预登记规则增量与RL准入。
