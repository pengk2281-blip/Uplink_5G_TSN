# Stage 8C-2 最邻近文献：约束、递推与控制语义

2026-10-04；继承8C-1。旧版原字节已归档到`artifacts/stage8c_contract/entry_snapshot/docs/VQ_NEAREST_NEIGHBOR_MATRIX.md`，旧Stage8C2收据保留。用户本轮明确授权更新本文，新增后继核查见§5。范围是有边界的主要近邻审查，不是穷尽检索或原创性认证。G1～G7有效，G8=false；本轮不训练。旧副本/访问失败见 `artifacts/stage8c2/source_review.json` 与 `retrieval_log.json`，新材料见`artifacts/stage8c_contract/`。

## 1. 全文闭合状态

| 项目 | 本轮获得及阅读 | 可用结论 | 未闭合部分 |
|---|---|---|---|
| Zhou et al., *Dual-mode Ultra Reliable Low Latency Communications for Industrial Wireless Control*, VTC2022, DOI 10.1109/VTC2022-Spring54318.2022.9860905 | Aalto机构作者稿N11，8 PDF页含封面；7页正文完整读取，业务表及调度段定位 | 正常/存活模式、历史失败与连续中断、共享PRB调度已存在 | 与本冻结UL/CQF模型数值不可直接等同 |
| Tirkkonen et al., *Optimized Survival Mode to Guarantee QoS for Time-critical Services*, ICC Workshops2021, DOI 10.1109/ICCWorkshops50388.2021.9473635 | Aalto作者稿N17，8 PDF页含封面；全文读取；PDF5 Eq.(6)视觉核查 | 生存时间=(M−1)T、M次连续失败、中间ACK反馈、下一新消息采用存活模式；没有重传旧消息 | 不是新鲜消息重传+CQF的联合区域 |
| Choi, *Rare-Event Analysis of Packet-Level Coding for URLLC via Virtual Queue*, TWC2023, DOI 10.1109/TWC.2022.3215664 | Adelaide机构元数据/摘要、bundles取得；仅LICENSE，无ORIGINAL；Deakin/出版社访问失败或空响应均登记 | 摘要明确接收错误序列入队、目标误码提供虚拟服务、分析burst/error QoS exponent | **全文及精确递推尚未取得；不能声称C2没有被此文覆盖** |
| Yang et al., *Burst-Aware Time-Triggered Flow Scheduling With Enhanced Multi-CQF in Time-Sensitive Networks*, ToN2023, DOI 10.1109/TNET.2023.3264583 | 原Waterloo PDF链接已重定向到主页；取得索引正文部分以及CQF-based_TSN公开README/27项文件树，树中无PDF | 已有TT+burst流、增强Multi-CQF、时间资源矩阵/可行动作 | **完整16页正文仍未闭合**；相关仓库作者归属/论文逐实现一致性未独立认证，不能冒称官方复现 |

公开地址：

- [N11 Aalto作者稿](https://aaltodoc.aalto.fi/server/api/core/bitstreams/0e4cb5a4-e913-425b-9525-ccd21a8d1a23/content)
- [N17 Aalto作者稿](https://aaltodoc.aalto.fi/server/api/core/bitstreams/17eccd9d-114b-4c92-be73-943ce75bf002/content)
- [Choi Adelaide机构记录](https://digital.library.adelaide.edu.au/items/c9086b3c-b4d6-4898-ad9f-899021a27335)
- [相关CQF公开仓库](https://github.com/zcheng19/CQF-based_TSN)

全文限制是来源访问限制，不是批准审查拒绝。未联系作者或其他人、未执行下载仓库代码、未购买文献。HTTP成功/空HTML不算论文取得。检索同名未命中不算新颖性证据。

## 2. 递推与决策语义对照

下表中的“无”指已阅读范围未采用该对象；“未知”指全文不足，不能据此排除。历史S编号沿用8C-1，本轮N编号指新增材料。相似公式不能只按名字判别。

| 近邻及阅读定位 | 约束对象/状态 | 递推、增长与服务意义 | 连续失期 | 联合机会 | 反馈/重传/CQF/可达性 | 对本候选的重合风险 |
|---|---|---|---|---|---|---|
| S03 Hamdaoui/Ramanathan 1995 DBP；作者稿全文、动态失败与优先级段，PDF3 Fig.2 | (m,k)-firm：任意k窗口至少m次按期；历史成功/失败窗口、距动态失败的距离 | 窗口移入最新deadline outcome，移出最旧项；不是VQ；距离失败越近优先，EDF用于相同优先级 | 能表达窗口/相邻失败；不是一般平均比例 | 共享处理器资源；没有本研究联合无线/CQF区域 | deadline显式；无本研究NR反馈/CQF | **C2高**：历史模式+临界边界保护早已存在，不能改名作原创 |
| S10 Demel et al. 2020 burst-error scheduling；全文§IV.B/C | 自上次成功的slot数Nsd；CLC burst风险 | 成功清零，失败延长；DS按−Nsd排序，CADS加CSI，backoff/failsafe改变MCS | 明确核心目标 | 多用户共享RA | 不重传；短周期无线，不含CQF | **C2高**：run-aware scheduling已有；本研究反馈与CQF只能作为模型差异，未必新方法 |
| N17 Tirkkonen 2021；PDF4 §II、PDF5 Eq.(6)、PDF7 Eq.(16)/(17) | M连续丢失触发outage，S=(M−1)T，目标PSO | 失败反馈触发存活模式、成功回正常；固定模式PER/反馈概率推导outage；没有Z/Y债务递推 | 明确 | 单用户资源效率分析，多用户留作后续 | ACK在下一新包前到达；失败旧包不重传；无CQF | **C2高**：存活压力/双状态控制不新；独立长期队列与联合窗口未在此文证明覆盖 |
| N11 Zhou 2022；PDF3表、PDF4 §II.B及后文资源实验 | dual-mode、剩余消息比特、SINR及服务存活 | 先存活模式用户，再以SINR/剩余比特排序，逐PRB更新；非VQ | 明确 | 多用户共享PRB | 历史反馈、模式自适应；无本研究UL重传/CQF链 | **C2高**：不能把“多用户survival优先”作为新增 |
| S09 Choi TWC2023；机构摘要**非全文** | reception-error queue、burst rare-event QoS exponent | 摘要：接收误码序列为虚拟到达、目标误码为虚拟服务；**精确符号/结算未知** | 明确相关 | 未知 | 摘要为无需反馈packet coding；本研究CQF未知 | **C2最高需补证**：已经有burst+VQ，尚不能排除递推重合 |
| S02 Hou/Kumar *Utility Maximization for Delay Constrained QoS in Wireless*，arXiv0908.0362v1；全文§III、VI及可行域 | timely-throughput q、信道成功率p、deadline frame；time-based debt | 有效服务不足累积债务，服务偿还；所有用户子集须满足资源可行条件，非单流边际拼接 | 非主要约束 | **已有联合可行域与debt scheduling** | **明确DATA+ACK slot、失败frame内重试**；共同period/deadline抽象，无本研究CQF | **C1高**：不可声称经典debt忽略反馈重传；新增区别须落到具体转移与控制律 |
| S05 Fountoulakis et al., arXiv2109.04784v2；全文 Eq.(13)、frame有限MDP段 | deadline批业务+AoI，最低交付率 | Z=max(Z−d,0)+q/T；frame服务项降低debt，Lyapunov权重引导有限MDP | 非主要burst合同 | **已有frame内联合控制** | deadline/随机接入；非本研究CQF | **C1高**：机会条件化的有限时域drift不是新原理 |
| S01 Neely 2011；全文 Eq.(3)/FIFO delay bound | ε-persistent辅助队列，稳定性和最坏等待时间 | 有积压时辅助到达ε，实际服务/丢弃降低虚拟队列；有界实际与虚拟队列导出等待界 | 不等于survival连续违约 | 单/多跳控制 | deadline最坏等待已有；允许drop，不保证每包成功；无本冻结CQF | 反证“传统VQ只描述平均量”；不得将其有界等待证明移植到本模型 |
| S06 Zhang et al., arXiv2411.01766v1；全文timeout virtual queues/Lyapunov/QMIX段 | timeout风险、层级学习控制 | 已有timeout虚拟状态和Lyapunov引导学习；具体更新按原文，不等同于本Z | 非本研究完整survival合同 | 层级资源决策 | 学习/超时耦合已有，非本研究精确链 | C1/C2与“层级VQ+RL”名称重合风险，不能只靠层级取名 |
| S07 Predictive Backpressure (MobiHoc2014)；全文 | 真实/预测队列、预测窗口 | lookahead预服务未来到达；必须检查预测信息假设 | 非主要burst | 前瞻资源服务已有 | 假定未来到达知识强于G1 | C1不得借oracle预测；仅当前已生成包的机会推演合法 |
| S08 DRR；全文 | 字节deficit与轮转公平服务 | quantum增加credit，发送扣除packet bytes；空队列按规则重置 | 无 | 包级共享服务 | 无deadline存活合同 | 字节credit≠SLA违约debt；“deficit/debt优先”不是新概念 |
| S13 Wu/Li regularity/fairness bandit；已登记作者材料 | 公平服务债务+距上次服务时间 | deficit与regularity联合影响调度 | 相关但非指定survival合同 | 多用户服务选择 | 无本研究全链 | C2的“债务+服务间隔”广义思想已有，需比较实际合同 |
| S12 TSN virtual queues；已读范围 | 逻辑/物理queue映射 | queue architecture不是SLA debt守恒 | 不同语义 | TSN资源映射 | TSN服务，非本Z | 别把“virtual”的同名硬件队列混作constraint VQ |
| S16 Yang ToN2023；索引§I、MDP部分及相关公开README，**非全文** | TT和burst业务的deterministic delay/jitter/reliability，time-resource matrix | enhanced Multi-CQF接收/服务规则；DRL分配interval，按schedulability/load balance奖励 | traffic burst≠consecutive packet error | **联合时间资源已有** | CQF明确；本模型NR准备/反馈重传未知 | C1/C2“混合流+CQF+RL”已有；未闭合不能认证组合新颖性 |

DBP作者稿：[原论文副本](https://minds.wisc.edu/bitstreams/15f52431-4cc7-4aa7-b397-070618182973/download)。无线debt区域：[Hou/Kumar](https://arxiv.org/html/0908.0362v1)。deadline有限MDP：[Fountoulakis](https://arxiv.org/abs/2109.04784)。等待上界：[Neely](https://ee.usc.edu/stochastic-nets/docs/wc-delay-infocom2011.pdf)。工业burst分析：[Demel](https://www.ant.uni-bremen.de/sixcms/media.php/102/14005/conference.pdf)。

## 3. 候选覆盖结论

### C1 联合服务机会条件化债务控制

- **已覆盖**：联合无线服务区域、debt/deficit scheduling、期限frame内有限MDP、weighted drift控制。单流边际“债务×可用机会”不是新贡献。
- **可保留对象**：在当前逐tick准备/反馈重传/CQF严格边界下，建立因果联合区域，区分机会成功数、净债务余量与反射后实际债务变化；已有算法可用同一对象。
- **潜在差异未认证**：本事件链下联合债务可行性的几何/复杂度/边界，是否形成新可证明结构，而不是旧MDP的参数实例。
- **筛选**：淘汰“新VQ机制/独立新控制律”身份；保留精确控制baseline与建模/分析工具。本轮没有足以进入8C-3的新方法。

### C2 存活约束驱动的类别/流VQ

- **已覆盖**：weakly-hard动态失败、burst-sensitive scheduling、dual-mode survival、误码burst VQ；多约束向量队列本身是经典做法。
- **可保留问题价值**：平均miss SLA与更新中断超限是不同合同；短期run与长期超限预算也不是同一状态。混合类别可以具有不同约束对象。
- **潜在差异未认证**：**同一无线—反馈—重传—CQF链下，平均失期与明确业务存活合同共同作用的可行边界/控制行为**。尚不能把这个组合称为原创。
- **阻塞**：Choi精确递推与Yang完整正文尚缺；η未由业务合同确定；按包超限与时间availability不能混称；小规模同信息DBP/风险保护已复现关键动作。
- **筛选**：保留C2业务约束研究优先级，暂缓新算法实现；不授予8C-3准入。

## 4. 不采用的宣传与检索结论

不使用“首次burst VQ”“首次H+VQ”“传统VQ无法处理hard deadline”“首次混合流层级RL”“没有搜到同名所以原创”等表述。全文缺口与尚未发现的覆盖部分分别登记。数学非冗余、决策差异、方法新颖性、独立性能是四个不同验收对象。

## 5. 本轮业务合同/控制缺口后继核查

### 5.1 新取得的完整正文

| 新来源 | 完整核查定位 | 状态/递推/控制语义 | 本研究差异与边界 |
|---|---|---|---|
| N20 Deng et al., *SmartDPSS: Cost-Minimizing Multi-source Power Supply for Datacenters with Arbitrary Demand*, ICDCS2013，作者公开PDF10页 | §III.A Eq12/13、III.B Eq14/15及两时间尺度控制段；本地`N18_availability.pdf/txt` | Y^+=[Y−s_dt+ε1{Q>0}]^+为ε-persistent延迟队列；X为电池能量的shifted状态，Eq14定义、Eq15充放电转移；availability由电池安全范围避免blackout | **不是outage时长VQ**。已有双时间尺度/availability虚拟控制，不能按标题误称它完整覆盖C2-T；也不能据此认定C2-T新颖 |
| N21 Larrañaga et al., *5G Configured Grant Scheduling for 5G-TSN Integration for the Support of Industry 4.0*, WONS2023，IFIP官方PDF8页 | §III～IV、Algorithm I/II，模型/traffic与资源切块全文 | TSCAI/5QI、period/packet size/gateway hold-forward及时延约束；packet overlap分组、资源分配/重规划；不是SLA或outage debt递推 | **已有端到端配置授权资源耦合调度**；不同于本probability/feedback DP，但不能把RAN—TSN资源接口本身视为首次 |

公开地址：[N20作者PDF](https://i.cs.hku.hk/~cwu/papers/wdeng-icdcs13.pdf)、[N21 IFIP全文](https://opendl.ifip-tc6.org/db/conf/wons2023/wons2023/1570866083.pdf)。新增source ID为N20/N21，保留原fetch文件名；继承N18仍指CQF仓库。SHA与响应信息见`artifacts/stage8c_contract/retrieval.json`，数值采用论文自己的单位，没有将能量queue移植到packet/time队列。

### 5.2 未完成的全文闭合，不能隐去

- Choi：再次核查Adelaide/Deakin公开记录与论文标题；Figshare public metadata接口403，OpenAlex此次429（不反复请求）。机构摘要只能确认错误序列/目标误码虚拟服务、iid/Markov rare-event分析、无需feedback；**精确递推、policy/control语义、证明条件仍未知**。既不能断言与C2完全不同，也不能虚构具体公式。
- Yang：原Waterloo路径仍重定向主页，搜索索引保有正文部分；此次OpenAlex只有publisher location、PDF空、OA未发现。此元数据不是“世界上没有全文”的证明。**16页全文仍未取得**，索引片段/仓库不是替代全文。不能认证它缺少survival/VQ/CQF联合控制。
- 没有向作者发送消息、购买文献或绕过publisher访问。一次网络沙箱不可达后的公共资料授权下载成功；HTTP403/429属于访问结果，不是论文内容证据。

### 5.3 新数学证据改变与不改变的结论

**C1新增**：相同单包H=(2,2)、realizable raw Z=(2.2,2,2)的三流例，局部LDF/DBP选A；共同权重Z/2下最优A续策略2.889，B/C3.04119。去掉retry或CQF后首动作差消失。G4完整样本空间256回放、差0。说明**静态局部规则与联合机会DP严格分离**；不说明finite-horizon drift失败，S05的经典框架可以解决。本例feedback delay置0仍分离，不能归因于反馈时延本身。

**C2新增**：同F,F,S及count超限，恢复0.625/1ms导致不同time DOWN；标准availability按时间，因此time合同优先，η_time可以从标准范围端点推导。η_count依然unknown。时间型VQ为普通平均约束递推，原创性未认证。

**可行性新增**：冻结p=.1、2attempts、周期2ms/S2ms业务的乐观不可用下界8.14359×10^-5高于标准较宽预算10^-6；不能将不满足的业务SLA当作VQ控制器承诺。既有G2研究profile未承诺该新合同，G1～G7不回退。

**保留结论**：C1有联合控制研究价值；C2-T有业务表达价值；vector冲突与finite budget可行性有分析价值。**未发现可认证的新的主VQ递推、原创control law或RL必要性。** C1是最近后续原型方向，但8C-3主创新准入仍暂缓。詳见`C2_BUSINESS_CONTRACT_REVIEW.md`、`C1_DBP_CONTROL_GAP_ANALYSIS.md`、`VECTOR_VQ_CONSTRAINT_CONFLICTS.md`。
