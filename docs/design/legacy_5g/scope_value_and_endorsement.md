# 分析评估 + 范围价值与背书检索 · 2026-09-15

> 对象：外部对"scope 收窄是否自绝于普适价值"的分析。
> 本文给出：**可吸收的五点（附核验）**、**必须修正的两处**、**范围价值的结构性论证**、**背书清单**。

---

## 一、总评

**方法论框架很好用（尤其 delimitation vs limitation 那组区分），但它把论证策略选弱了**——
主证用了"同行也都这么限定"（**惯例论证**），而我们手里有两类**强得多**的证据：
**实测（B1-2）+ 标准上限（12 CG/UE）+ 结构性证书（DE-3）**。
惯例只能作支撑，不能当主证。

---

## 二、应吸收的五点（已逐条核验）

### 2.1 delimitation vs limitation 的区分 ✅ 采纳

**主动选择的边界（delimitation，可控）vs 控制不了的不足（limitation）**——这是我们自己的战略选择，
不是缺陷。审稿人确实更愿意看到"边界清楚且论证充分"，因为**预期被提前设定，反而减少"你为什么没做 X"的攻击**。

→ **用途**：给开题答辩提供一套现成词汇。**"怕被说窄而把 scope 写虚，才是最大风险"**这句判断正确。

### 2.2 三类限定分开陈述 ✅ 采纳，且比我原来的三层更细

| 类 | 内容 | 评委接受度 |
|---|---|---|
| **架构事实** | 跨域无联合（R16 透明网桥） | 最硬——**引标准即可，不可改** |
| **部署选择** | GF、不逐流配相位（可改但有代价） | 把替代路径列为**对照基线** |
| **建模简化** | 单小区、SIC 门限抽象 | 明确列为 **future work** |

→ 比我此前"给定/选择/排除"三层更好：**它把"被量化的基线"与"留给未来的简化"分开了**。

### 2.3 三层 scope 图（内核 / 中层 / 外层）✅ 采纳——**而且它引的 DE-3 我核实了，是真的**

它的核心命题是"**限定的是验证环境，泛化的是机制与判据**"。这不是修辞：手稿 **DE-3** 就是这层的中层载体
（§四详述）。

### 2.4 五条"限定死才真没价值"的自检 ✅ 采纳为 checklist

换组参数结论反转｜限定场景现实中不出现｜机制无外推｜偷偷限定假装普适｜限定后问题变得平凡。
**第 1 条它引了 R209，我核实属实**：
`R209_CROSS_MODEL_ROBUSTNESS_AND_TRANSFER_LAW`（`reproduction/assumptions.py:7843`）——
"合理核心 **16/16 有 onset，跨度仅 0.0376**（0.2353–0.2729）"。**数字准确。**

### 2.5 TCCN 收稿范围 ✅ 核实属实

> *"…in all kinds of communication networks and systems **regardless of type of traffic, transmission
> media, operating environment, or capabilities of communicating devices**."*
> —— IEEE TCCN Aims & Scope（IEEE Xplore / ComSoc 官方 PDF）

引文准确。**但由此推出的结论要比它保守**（见 §3.2）。

---

## 三、必须修正的两处

### 3.1 论证策略：主证不该是惯例

"同类 IEEE 期刊论文都在 single-cell / static / BS-unaware 假设下发表"——**这条是对的，但它是惯例论证**，
而且存在一个**漏洞**：同行的单小区、perfect SIC 属于**建模简化**（不改变所解的问题），
而我们的"免逐流相位规划"是**部署选择**（**改变了所解的问题**）。
审稿人完全可以说："他们的简化不改变问题，你的选择改变了。"

→ **正确的证据次序**：

| 次序 | 证据 | 性质 |
|---|---|---|
| **主证** | **DE-3 结构性证书**（§四） | **模型内已证：塌陷是结构性的，不是偶然的** |
| **主证** | **B1-2 实测**：仅升级授权不解决对齐域 | 排除项**已被测试**，不是被回避 |
| **主证** | **12 CG/UE 标准上限** | 逐流配置**标准不允许** |
| **支撑** | 惯例（同行同样限定）＋ IEEE Network 2025（配置式方法不够用） | 说明这是领域共识 |

### 3.2 ⚠️ TCCN 契合度被它说轻了——这是它最大的疏漏

它说"scope 收窄丝毫不影响选题契合"。**主题范围确实没问题，但期刊身份有问题。**

**TCCN 的四大学科方向是：(i) cognitive radio；(ii) AI-empowered communications；
(iii) AI-empowered networking；(iv) AI-empowered resource management。** 其自我定义是
*"the applications of **perception, learning, reasoning, memory and adaptive approaches**"*。

**我们论文的标题级主张是一个确定性、非学习的机制。** 而手稿里 `cogniti`（不分大小写）
**只出现 1 次**（L399：*"cognition informs (regime monitoring, census re-index triggers)"*）。

→ **真实风险**：投稿时会被问"这为什么投 TCCN？"
→ **必须在开题阶段就补**：把"**认知**"框架写足——
认知体现在**感知 → 规则选择**（regime 作为可观测配置知识驱动规则切换，见手稿 §VI-A 决策表），
**而不是策略网络**；再加上"**何时不需要认知/学习**"的边界讨论。
这与手稿的"学习层边界（C3'）"合起来才构成完整的认知卡位。

---

## 四、范围内是否有真实意义：**DE-3 给出了模型内的结构性证明**

这是本轮最有价值的发现。手稿 **DE-3**（L2448，R218）给出的是一条**可迁移的证书**：

> 塌陷起点只当 `μ = Λ/(K·N_CTU)` 超过 `μ_min(K_max, thr)` 时存在，故
> **`Λ_safe = μ_min(K_max, thr) · K·N_CTU`**；**跨系统该引每槽形式**
> `(Λ/K)_safe = μ_min · N_CTU`（arrivals per slot）——因为**每槽到达与竞争单元在每个此类系统中都是物理量，
> 而 `Λ` 与 `K` 是帧约定**。

**关键数字**：

| 项 | 值 |
|---|---|
| 生产工作点 `μ` | **0.7766** |
| 证书 `μ_min` | **0.20** |
| 生产 `Λ` | **49.702** |
| 证书 `Λ_safe` | **12.8** |
| **超出倍数** | **3.883×** |
| 要逃出窗口需 `K·N_CTU` 增长 | **同样 3.883 倍** |

> **手稿原话**：*"The production collapse is therefore **STRUCTURAL rather than incidental**:
> no amount of parameter tidying removes it, which is precisely why the remedy has to be the spreading
> this paper proposes."*

**这一条直接回答"范围是否有真实意义"**：不是"我们挑了个窄角落"，而是
**在模型内已证明该工作点距证书 3.883 倍——塌陷是结构性的，靠调参数消除不掉**。

**并且它同时给出可迁移的判据**：

> *"Because the criterion is stated in the system's own parameters, **transfer is a CHECK rather than a
> claim**: any system with an **aligned time lattice, periodic arrivals, a shared contention pool and a
> finite retry cap** evaluates **one inequality**, and every such prediction is **falsifiable without this
> paper having measured any of them**."*

→ **"窄的是验证环境，可迁移的是判据"这句话，有硬载体。** 任何满足那四个条件的系统，
代入一条不等式即可自测——**这是把"范围有限"转化为"可被别人复用"的最强形式**。

---

## 五、范围价值的四条论证（可直接用于开题）

| # | 论证 | 依据 |
|---|---|---|
| 1 | **场景被标准与工业界目标化**（不是虚构角落） | 3GPP mMTC/uRLLC；IEEE Network 2025；联通白皮书 |
| 2 | **排除项已被测试且失败**（不是被回避） | 手稿 **B1-2**：仅升级授权不解决对齐域，`det_lo_align` 停在 slot-0 的 TSN 边界 |
| 3 | **排除项受标准上限约束**（不是不划算，是不允许） | **3GPP 每 UE 最多 12 个 CG 配置**（Computer Communications 2024 转引，**条款号待一手核**） |
| 4 | **塌陷是结构性的**（不是偶然，调参数消不掉） | **DE-3**：生产工作点超证书 **3.883×** |

**外加一条稳健性**：R209 跨模型扰动 —— **16/16 有 onset，跨度仅 0.0376**。
**外加一条可迁移性**：DE-3 的一条不等式判据。

---

## 六、背书清单（本轮检索并核实）

| # | 出处 | 用来背书什么 | 核实状态 |
|---|---|---|---|
| 1 | **IEEE Network** 39(3):99–107, 2025, DOI **10.1109/MNET.2025.3556002**（Egger, Dürr, Varga, et al.） | 配置式 TSN/DetNet 方法**不足以应对运行时不确定性**，导致 QoS 受损或 **scalability issues**；并**列出 open research questions** | 检索片段已确认 |
| 2 | *5G configured grant scheduling for seamless integration with TSN industrial networks*, **Computer Communications** 2024 | **3GPP 每 UE 最多 12 个 CG**；逐流处理 grant 在流周期不同时产生冲突 | 二手，**条款号待一手** |
| 3 | **中国联通《5G-TSN 技术发展白皮书》**（2024 MWC） | "**客户侧业务配置导入困难，目前难以齐套规模部署**" | 报道已确认 |
| 4 | **IEEE TCCN Aims & Scope**（官方） | 主题范围覆盖 PHY→应用，**不限流量类型/传输介质/运行环境** | ✅ 已核实引文 |
| 5 | 手稿 **DE-3**（R218, L2448） | **可迁移的无塌陷证书**（一条不等式） | ✅ 已核实原文 |
| 6 | 手稿 **R209**（`assumptions.py:7843`） | 跨模型稳健性：**16/16 有 onset，跨度 0.0376** | ✅ 已核实数字 |
| 7 | K. Zanbouri et al., *IEEE COMST* 27(4), 2025 | 跨域联合调度工作多为**优化/学习型** | 已有 |

---

## 七、开题可直接用的三样东西

1. **三类限定分开讲**（架构事实 / 部署选择 / 建模简化）——对应三种不同的应答方式；
2. **三层 scope 图**（内核＝DE-3 证书验证；中层＝一条不等式可迁移；外层＝基线或 future work）；
3. **一句收口**：*"窄的是验证环境，可迁移的是判据——任何满足『对齐时间栅格 + 周期到达 + 共享竞争池 +
   有限重传』的系统，代入一条不等式即可自测，且该预测无需本文测量即可被证伪。"*

> ⚠️ **但第 3 条之前，先补 §3.2 的认知框架**——否则 TCCN 契合度这一问会被追着打。

---

## 八、对"最接近已有工作"检索的评估（2026-09-15 追加）

### 8.1 总评

**思路对**（主动找最近邻做背书 + 主动找反例），**三层背书地图的形式可用**。
但**竞争风险清单不全**，且据此推出的"三方向交叉空白"**偏乐观**。

### 8.2 核验结果：两条点名风险

**✅ ToN 2023 属实，且摘要逐句对得上**
**D. Yang, Z. Cheng, W. Zhang, H. Zhang, X. Shen**, "Burst-Aware Time-Triggered Flow Scheduling
With Enhanced Multi-CQF in Time-Sensitive Networks," ***IEEE/ACM Transactions on Networking*,
vol. 31, no. 6, pp. 2809–2824, Dec. 2023**（2023-04-13 出版）。DOI: **10.1109/TNET.2023.3264583**。
被引 **122+**。

- ✅ 原话属实：*"the existing resource scheduling algorithms of CQF model **only focus on periodic
  time-triggered (TT) flows without consideration of bursting flows**"*；
  研究 mixed-flow（TT + burst）调度，**最大化可调度流数**与负载均衡
- ✅ **对我们有用的一点**：这句 gap 陈述**直接背书我们的"周期—事件混合"前提**
- ⚠️ **但作者单位写错**：Dong Yang / Zongrong Cheng / Weiting Zhang / Hongke Zhang 是**北京交通大学**，
  **只有 Xuemin (Sherman) Shen 在 Waterloo**。写成"Yang et al. (Waterloo)"不准确
- ⚠️ **"几乎同构"偏强**：它是**有线 TSN**，且**重新设计队列模型（Enhanced Multi-CQF）+ TimeDRS（DRL）**；
  我们是**网关服务顺序**（不改队列模型）＋确定性最优性证明。**同的是母题，不是问题**

**✅ Xiang 2025 属实**（IEEE Xplore doc **11086713**）
"Delay-Aware Cross-Domain Scheduling and Resource Allocation for 5G-TSN Networks"。
- ✅ 原话属实：*"Existing solutions either **overlook the mismatch between TSN and 5G scheduling
  mechanisms** or focus on **single-domain optimization**"*；联合优化 **CQF injection slot offset**、
  RB 分配、发射功率
- ⚠️ **但它的"混合"是 URLLC + eMBB（QoS 类），不是周期 + 事件**——**与我们不同轴**，
  重叠比该分析说的小

### 8.3 🔴 最重要的修正：竞争风险清单**至少漏两篇**

| 漏掉的工作 | 内容 | 为什么也是风险 |
|---|---|---|
| **W-CQF**：*A Cross-Domain Cooperative Scheduling Scheme for End-to-End Deterministic Communication in 5G-TSN Integrated Networks* | 把 CQF 扩展到 5G；**(1) offline static planning 用 Network Calculus 优化 traffic injection times + 负载均衡 + 最大化可调度 TS 流；(2) online dynamic allocation**；明确对比 **uncoordinated CQF (UC-CQF)** | ★ **它的"负载均衡 + 注入时刻"与我们最近，而且它把"uncoordinated"当基线**——正是我们的 scope |
| **Cross-Domain Joint Scheduling Framework to Mitigate Latency Jitter**（doc **11374266**） | 联合优化 5G 无线资源 + TSN 交换机 **GCL 配置**；5G 时延概率模型含移动性；**offline two-stage** 优化最小化时延方差 | ★ 它的框架措辞是 *"a fundamental conflict arises **at their interface**"*——**与我们的"跨段接口"几乎同一句** |

→ **结论**：**"三方向交叉空白"应改为"交叉处很拥挤，但全部走付费信息路线"**。
跨域阵营 2023–2026 极其活跃（Xiang 2025、TUM 2025、W-CQF、jitter framework、DRL-joint、
GF-CQF GLOBECOM'24、自适应 MCG ICCC'25…）。

**但 delta 依然成立，只是措辞要换**：
⛔ 不能说"没人做跨域"；✅ 应说"**没有人在不做逐流配置、不做跨域联合规划的条件下，给出可达上界**"。
**它们全部突破局部信息约束**——这恰是该分析自己说对的一句。

### 8.4 应吸收三点

1. **三层背书地图的形式**（每层给"它背书什么 + 我的 delta"）—— 开题可放。
2. **主动找反例**——方向对，但**清单要从三篇扩到五篇**（补 W-CQF 与 jitter framework）。
3. **"它们越强，你的零信令对照越有力"**——判断对，**但有一个前提**：
   ⚠️ **不得声称与跨域联合优化器"打平"**。我们能主张的是：
   **局部信息达到本模型自身的上界**（DE-3 / 随机扩散等价 / 离线匹配最优），
   **而不是**与他们的联合优化结果持平——那是两个不同模型的最优。

### 8.5 必须修正的两处表述

- ⛔ **不要写"没有工作回答'仅凭本地信息能逼近到什么上界'"**：
  **Máté et al., *Asynchronous TAS*, J. Network Syst. Manag. 2022** —— "无需时钟同步、无需网络规划、
  无需集中控制器，仅靠交换机端口本地进程做 TSN 确定性"——**在有线 TAS 里回答过**。
  → delta 应写成"**在有线 TAS 之外、在 5G 免授权跨域上行中**"。
- ⛔ **"13 篇都可进 Related Work"应分级**：
  **原则背书**（INFOCOM'15 EDF 最小化丢失；MobiHoc'18 age 驱动调度）**不是"问题相关工作"**，
  硬塞进 Related Work 会显得堆砌。它们应出现在**方法论依据**处，而非文献综述里。

### 8.6 与内部锚互补，不可互相替代

| 层 | 来源 | 回答什么 |
|---|---|---|
| **方向背书** | 外部 13 篇（含本轮补的 2 篇） | 这个问题重要、这条路线成立 |
| **范围正当性** | 内部 **DE-3 证书 + B1-2 + 12 CG/UE** | 为什么这个窄范围是**被迫**的、可迁移的 |

→ **答辩两部分都要**：外部说明"不是民科"，内部说明"不是偷懒"。
