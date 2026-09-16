# 「研究背景与问题提出」立论的文献验证报告

> 对象：用户提供的四段立论（背景与根本矛盾／空口侧问题线索／TSN 与跨域侧补刀／收口与研究目标）。
> 方法：**反例优先**——先找最接近的最近邻与最强反例，再判每条论断是否站得住。
> 检索：5 组 web 检索（2026-09-16）。**核验深度=摘要/引言片段**，非逐篇读全文；预印本另标。

---

## 一、判断依据（我凭什么判）

| 判据 | 用法 |
|---|---|
| **是否有可引的一手依据** | 标准条款 ＞ 顶刊 ＞ 会议 ＞ 预印本/草案 |
| **是否已被他人提出** | 若已被提出 → ⛔ **不可当自己的发现**，只能**引作同盟**并写清 delta |
| **是否有最近邻** | 找"最像我们"的工作；若其约束更弱（信息更多）→ delta 可立；若约束相同 → 侵入 |
| **最强反例是否被堵** | 逐个问"评审会拿哪篇反问" |
| **是否存在否定性证据** | 找"同一规律已被独立文献印证"的证据，用以替代自证 |

---

## 二、逐条论断判定

| # | 立论中的论断 | 判定 | 支撑（可引） |
|---|---|---|---|
| **1** | 5G 时频二维多址 vs TSN 时域调度，**调度粒度固有失配** | ✅ **成立（有顶刊＋标准级支撑）** | Zhang et al., *IEEE TII* 20(12):13513–13525, 2024：**"the heterogeneous access mechanisms and scheduling resolutions between 5G and TSN make it still intractable to schedule 5G and TSN resources jointly"**；IETF draft-tang：**"TSN 时隙在数百 μs 级，5G 在 ms 级，故引入 mini timeslot"** |
| **2** | 逐流配置/联合规划带来**信令开销、RRC 重配置延迟、资源上限** | ✅ **成立，且有一手标准依据** | **3GPP TR 38.825 §6.5.2 表 6.5.2-1 第 4 行**：TSN 周期非 NR 时隙整数倍时，缓解手段即"**RRC 重配置**／更高效的时序调整"；**TS 38.331** `maxNrofConfiguredGrantConfig-r16 INTEGER ::= 12`（每 UE 最多 12 个 CG）；Larrañaga et al., *Computer Communications* 226–227:107930, 2024 明言前作**不符合 12-CG 上限** |
| **3** | 免授权研究**普遍以稀疏事件流为假设**，工业**以周期同步流为主** | ✅✅ **成立，支撑最强** | Liu, Larsson, Yu, Popovski, Stefanović, de Carvalho, *IEEE Signal Processing Magazine* 2018（arXiv:1804.03475）：**"device activity patterns are typically sporadic…only a small and random fraction of all devices are active"**；Jacquelin, Vilgelm, Kellerer, *WONS* 2019：**"IIoT communication patterns are typically sporadic"**；Larrañaga et al. 2024：**"Industrial applications predominantly generate periodic and deterministic traffic"** |
| **4** | 无线侧不确定性使 **GCL/TAS 预配置困难** | ✅ 成立 | arXiv:2503.19555：**"the jitter introduced by 5G/6G may cause packets to not be transmitted according to the TAS schedules, resulting in potential failures"**；arXiv:2602.21444：**"5G/6G would require a CQF per TSN stream…may signify a large implementation complexity"**、**"synthesizing such GCLs is a computationally complex task → controller is centralized and has a global view"** |
| **5** | 少数异步方案**仍依赖跨层信道与队列信息**，并非纯本地决策 | ✅ 成立，**且附带额外弹药** | **ATS（IEEE 802.1Qbr）**：不依赖全局时钟同步，但采用**逐跳逐流整形（per-hop shaping per flow）**→ 需逐流状态，非纯本地；且文献指出 **"well suited for sporadic traffic, while for periodic traffic with moderate to high loads it is outperformed by TAS"** |
| **6** | 跨域联合调度需全局流信息、部署代价高 | ✅ 成立 | arXiv:2602.21444（CNC 集中、全局视图）；arXiv:2511.23373（**依赖 CNC 的 PSFP 计划**预分配资源以对齐 TAS）；v7 §8.4 现有 6 条跨域条目 |
| **7** | **"在'仅具本地信息'的约束下…尚未得到系统研究"** | ⚠️ **过强，须重写** | 见第三、四节 |

---

## 三、🔴 冲击 A：立论的**前提**与 3GPP 首选方案相抵触

**证据**：3GPP TR 38.825 §6.5.2 表 6.5.2-1 第 1 行原文——

> "Knowledge of TSN traffic pattern is useful for the gNB… The provided information should at least include
> **message periodicity, message size and reference time/offset**… since Core Network interacts directly with
> the TSN network and possesses all the required information, **it is preferred for this information to be
> signaled from the Core Network**."

**含义**：标准给出的首选路径，正是把**周期与参考时间／偏移**（即我们想"本地化处理"的那个量）**从核心网下发给 gNB**。

**后果**：⛔ "网络侧不掌握每条流的周期与偏移"**不是事实**，而是**我们选择不走那条路**。

**必须做的三件事**：
1. 把局部性写成**部署选择**并给代价论证（不逐流配置资源与发送时刻 ＋ 运行期不交换控制信令）；
2. 把"核心网下发周期/偏移"（即 TSCAI 一类）**作为基线阶梯的一档**——否则等于忽略最强的反例；
3. 缺口改写：**不是**"网络侧没有这个信息"，**而是**"**在不上报这条信息的部署形态下，端到端确定性可保证到什么程度**"。

---

## 四、🔴 冲击 B：最近邻比我先前判断的更近

| 工作 | 它做了什么 | 为什么构成冲击 | 我们的 delta（须如此写） |
|---|---|---|---|
| **DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks** ⚠️（出处待钉） | **用 CG 的 starting offsets 影响下游 TSN 的注入时刻**以缓解队列溢出；做 **AoI 感知的"去中心化"调度**（多个**局部 actor** ＋ **中心 GAT critic**） | 它**已经**在"用起始偏移控制注入相位"，且自称 decentralized | 它依赖**学习＋中心 critic**；本课题问的是**不用学习、不依赖中心量**时能保证到什么程度 |
| **FDRS / GF-CQF**（*IEEE*, doc 10901200） | GF-CQF 架构 ＋ **分布式**实时调度（MARL），agent **在 BS**，输入是"5G 传输性能 ＋ TSN 资源状态" | 它自称 **distributed / decentralized**，也用 GF＋CQF 组合 | 其决策点**仍在网络侧（BS）**且输入是网络侧可观测量 → 与"设备本地信息"不同轴 |

**由此得出一个关键澄清（这是本轮最有用的结论）**：

> 文献里的 **"去中心化／分布式"指的是"决策点分散在 gNB／网桥"，并且仍依赖网络侧可观测量、中心 critic 或学习**；
> **不是**"决策只能由设备自身与网关本地信息做出"。

**因此「较少利用周期业务自身的时间结构，也较少延伸至下游 TSN 网关」这句必须删掉**——它不成立
（DecAge 用了 CG 偏移；FDRS 延伸到了 TSN 注入槽）。**站得住的写法**是：

> 现有跨域工作确实利用了周期结构，但其方式是"**从 CNC／核心网取得全网的调度计划或流的周期与偏移**"，
> **以网络侧信息为前提**；本课题问的是**去掉这一前提**之后的可达性。

---

## 五、论点是否成立、是否为真实问题

**成立的部分（三条支点都有独立文献/标准支撑）**：
① 两域调度粒度异质且联合调度困难（TII 2024）；② 免授权的默认假设（稀疏事件）与工业实际（周期同步）错配（SPM 2018 / WONS 2019 vs Computer Communications 2024）；③ 集中规划的代价与重配置脆弱（TR 38.825 / 12-CG 上限）。

**是真问题，但"真"的位置要挪**：
> 真问题**不是**"没人研究过局部信息约束"，**而是**"**信息的可获得性**与**可达到的确定性强度**之间存在一条尚未被系统刻画的对应关系"。
> 这条规律**已被独立文献间接印证**：ATS 放弃全局时钟同步后，**适合稀疏业务却在周期性中高负载下劣于 TAS**——说明"信息/同步越少、周期业务越吃亏"并非我们的猜测。

**"尚未系统研究"这一句的可用形式**（保留文献空白的位置，但不作为贡献来源）：
> 现有工作或**依赖网络侧全网计划**（CNC/PSFP/GCL）、或**依赖跨层可观测量与学习**；
> **在"决策点仅具本地信息、不逐流规划、不做跨域联合"这一形态下，可达性与边界尚不清楚。**

---

## 六、研究价值与已有工作背书

| 维度 | 结论 |
|---|---|
| **可比基线** | 充足。逐流 CG（12-CG 上限）、CNC/PSFP 计划、CN 下发周期与偏移、ATS、跨域联合、学习型——**每一档都能找到具名工作** |
| **理论工具的背书** | 调度理论（截止期调度、对偶/割）、凸性下界、势博弈 —— v7 §8.7 已收（Gardner/Borst/Harchal-Balter 等） |
| **缺口背书** | **有"同型"但无"同题"**：多篇工作以"…remains insufficiently characterised"／"still an open issue"作缺口陈述（如 TR 38.825 语境、arXiv:2608.14386"scalability…insufficiently characterised"）。**这种句式在文献里是通行做法**，可放心采用 |
| **风险** | **没有一篇完全同题的工作来背书"局部信息约束下的可达性"** → 因此 delta 必须写准（见第四节），否则会被最近邻侵入 |

---

## 七、建议采纳的**新增条目**（含核验程度）

| 条目 | 核验 |
|---|---|
| Larrañaga-Zumeta, Lucas-Estañ, Gozálvez, Arriola, "5G configured grant scheduling for seamless integration with TSN industrial networks," *Computer Communications*, vols. 226–227, art. 107930, 1 Oct. 2024. DOI 10.1016/j.comcom.2024.107930 | ✅ 卷期/文号/DOI 已核 |
| Y. Zhang, Q. Xu, C. Chen, M. Li, X. Guan, T. Q. S. Quek, "Seamless Scheduling for NFV-Enabled 5G-TSN Network: A Full-Path AoI Based Method," *IEEE TII*, 20(12):13513–13525, Dec. 2024. DOI 10.1109/TII.2024.3396299 | ✅ 卷期页/DOI 已核 |
| 3GPP, "Study on NR to support non-public network and TSN," *3GPP TR 38.825*, §6.5.2 表 6.5.2-1 | ✅ 条款已核（**建议正式引此为"重配置脆弱"与"CN 下发周期/偏移"的一手依据**） |
| L. Liu, E. G. Larsson, W. Yu, P. Popovski, Č. Stefanović, E. de Carvalho, "Sparse Signal Processing for Grant-Free Massive Connectivity," *IEEE Signal Processing Magazine*, 2018（arXiv:1804.03475） | ⚠️ 卷期页待补 |
| A. Jacquelin, M. Vilgelm, W. Kellerer, "Grant-Free Access with Multipacket Reception: Analysis and Reinforcement Learning Optimization," *WONS* 2019 | ✅ 会议已核 |
| "DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks" | ⚠️ **出处/年份待钉** |
| *（对照最近邻）* H. Liu, M. Li, F. Gu, Q. Li, W. Zhang, S. Guo, "End-to-End Flow Scheduling Optimization for Industrial 5G and TSN Integrated Networks," IEEE（doc 10901200；GF-CQF + FDRS） | ⚠️ 年份/会议待核 |
| **复现靶标完整题录**：J. Zhao, T. Wang, H. Tong, N. Yang, C. Yin, D. Niyato, "A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems," *IEEE TCCN*, vol. 12, pp. 2339–2354, 2026 | ✅ 作者/卷/页已核 |

> ⚠️ **预印本（arXiv:2503.19555、2602.21444、2608.14386）与 IETF 草案**：可作**佐证**，
> 正式开题中建议**只在不承担关键论断时引用**，或明确标注其性质。

---

## 八、结论与五个动作

**立论骨架成立**，问题不在"站不住"，而在**把三件事说得比证据更强**：
缺口写成了空白、前提写成了事实、delta 写成了"没人做"。

| # | 动作 |
|---|---|
| 1 | **补引**：粒度失配 → TII 2024；稀疏假设 → SPM 2018 / WONS 2019；重配置脆弱 → **TR 38.825** |
| 2 | **前提改写**：局部信息 = **部署选择**（＋代价论证），不作事实断言 |
| 3 | **把"CN 下发周期/偏移"放进基线阶梯**（否则漏掉最强反例） |
| 4 | **删「较少利用周期业务自身的时间结构，也较少延伸至下游 TSN 网关」**，改为"依赖网络侧计划为前提" |
| 5 | **缺口改写**：从"尚未系统研究"改为"**在该部署形态下可达性与边界尚不清楚**" |

---

# 附论：「检索不到同题工作」能否作为价值判据（2026-09-16）

## 一、结论先行
**不能。** 它既不能证明有价值，也不能证明没价值——因为"检索不到"至少有三个来源，
而三者在检索结果里**长得完全一样**：

| 成因 | 含义 | 概率（本例判断） |
|---|---|---|
| ① 真的没人做 | 空白真实 | **低** |
| ② **术语不同** | 同一件事被叫作别的名字 | **主因** |
| ③ 检索范围有限 | 换库/换语言/换语域就有 | 中 |

**本例的判据**：本轮检索到的最接近的两篇，一篇自称 **decentralized**、一篇自称 **distributed**
（DecAge；FDRS/GF-CQF）——**同一件事已经以别的名字存在**，故②为主因。
⇒ **不得把"没有同题工作"当作最前沿的立论证据。**

## 二、三种成因的**可操作**区分法

| 要区分 | 做法 |
|---|---|
| ① vs ② | **改按"轴"检索，而不是按"名字"检索**：把问题拆成 **约束轴**（no global info／no coordination／stateless／autonomous／blind／uncoordinated）与 **结论轴**（bound／limit／achievability／price）。**两轴交叉仍为空 → 才支持"真空白"**；按名字空、按轴不空 → 是术语问题 |
| ② vs ③ | 同义词穷举 + 换语域：**decentralized / distributed / autonomous / self-organizing / local / stateless / blind / uncoordinated / asynchronous（ATS）/ 802.1Qcc 去中心化配置 / NR sidelink Mode 2 分布式资源选择**；再换库（IEEE／ACM／arXiv／CNKI）、换语言、查**标准与草案**（TR／TS／IETF draft）与专利 |
| 是否只是"没人形式化" | 与"没人做这件事"**必须分开**：最近邻可能在**做**这件事（分布/去中心化调度），但**没把它当成"界"的问题来问**。这才是本课题真正的（较窄但站得住的）空白 |

## 三、判据：**约束必要性检验**（三步闸门，决定性）

```
闸门 1  按「约束轴 × 结论轴」检索 → 搜得到同题吗？
         搜到 → 不是空白；任务转为写清 Δ（可归因）
         搜不到 → 进闸门 2

闸门 2  放开"局部信息"约束后，问题是否已被解决？
         已被解决 → 价值 = 「信息代价」（本课题的价值来源，成立）
         仍未解决 → 切口与"信息"无关 → 价值低 ⚠️

闸门 3  答案是否"不显然"？是否存在非平凡结构，使局部信息恰好够 / 恰好不够？
         显然 → 问题退化（要么显然够、要么显然不够）→ 价值低
         不显然 → 价值成立
```

**本例在三道闸门上的实测结果**：
- **闸门 1**：按轴检索**搜到了**（DecAge／FDRS）→ **不是空白**；且按轴还搜到了 **802.1Qcc 的去中心化配置架构选项**（说明"无需中心规划"在 TSN 侧**不是新概念**，新颖性必须落在**空口段的局部信息约束**上，而不是"去中心化"本身）。
- **闸门 2**：**放开约束后问题已被解决**——允许全局信息时，存在 CNC／PSFP／GCL 规划与 CN 下发周期与偏移的成熟路径（v7 §8.4 六条 ＋ TR 38.825）→ ⭐ **价值＝信息代价，成立**。
- **闸门 3**：**答案不显然**——ATS（放弃全局时钟同步）**适合稀疏业务、却在周期性中高负载下劣于 TAS**：**同样是"少要信息"，在不同业务结构下一个够、一个不够**。这就是"非平凡结构"的独立证据。

## 四、缺失同题工作的**双面后果**（须一并承认）
- **好处**：不必在别人的点上做增量比较。
- **代价**：**结论缺"外部锚"** → 评审更容易质疑"你的问题是否被正确定义"。
  ⇒ 因此**最近邻必须写准**（把 DecAge／FDRS／ATS 摆在明处），用它们**替代**缺失的同题工作来锚定问题。

## 五、红队：什么情况下这个问题**确实没价值**
1. **约束不真实**：若现实中总有代价可忽略的替代通道 → 约束是人为的。⚠️ **TR 38.825 的"preferred…Core Network"正是这条威胁**，必须以代价论证正面回应。
2. **答案平凡**：若"局部信息不够/够"显而易见 → 闸门 3 失败。
3. **无边界可给**：只能给"某启发式表现如何" → 退化为工程报告（这与"判据形态"要求直接冲突）。
4. **不可证伪**：结论是"我们更好"而无外部可检验性 → 与"判据可代入自测"冲突。
5. **结论会过期**：点值型结论随技术迭代失效；**阶/界型结论不过期**。
