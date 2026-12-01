> [!WARNING]
> **ARCHIVED / SUPERSEDED HISTORICAL DRAFT (`v4.6` ERA — DO NOT USE FOR SUBMISSION!)**
> 本文稿保留自早期 `v4.6` 阶段，包含已过时的旧口径数字（如 `0/1920`、`Global 28-Test`、`39.03%` 改写率、`3.26 KB` 权重口径等），与当前统一跨层版本 `v5.1 (OARC-v4)` 及后续单一正式盲测数据源不兼容。**严禁与新版实验数字混用或直接用于投稿。** 仅作历史存档参考。

# 面向6G-TSN混合流的虚拟队列引导强化学习调度研究

**摘要**：面向未来第六代移动通信（6G）确定性工业网络与时间敏感网络（TSN）深度融合的上行接入场景，基站需在有限上行时频资源块与下行控制信道授权预算约束下，仅依据存在传输与测量滞后的因果状态信息，同时满足周期性工业控制业务的严苛有限时域端到端按期率约束，并最大化异步监测业务的交付效率与最差终端公平性。现有研究直接引入标准安全强化学习（Safe-RL）时暴露出两项深层机理失效：其一，无线解码、重传与TSN门控放行引入的多批次反馈滞后，使常规结算时刻奖励分配产生高达38.4%的跨批误归因，导致策略在零失守安全操作点严重依赖部署期规则兜底（82.3%决策批被改写，强化学习真实自主率仅58.6%）；其二，静态权衡因子与无界神经效用难以在标称工况保持零效率损失的同时抵御非平稳无线信道冲击。为此，本文提出一种融合**因果父授权信用归因约束策略优化（CPG-CPPO）**与**训练—部署解耦双通道在线风控（OARC-DynV及Lex-BBF）**的虚拟队列引导强化学习调度框架。在训练阶段，构建无折现回报与违约代价严格守恒的父授权批次异步奖励回溯与截止期跳过窗口周期违约回溯机制，消除跨批信用污染并将每步动作—奖励对齐相关性提升83.2%；在推理阶段，设计仅含225参数（3.26 KB）的置换等变有界效用虚拟队列策略网络，通过精确二次求根Freedman–Bernstein链路违约检验与双向滑窗HARQ往返时延驱动非对称动态权衡因子$V(t)$（在链路恶化时将保护流虚拟队列支配阈值压缩10.82倍），并与离散时间词典序随机预算屏障滤波器Lex-BBF协同形成正交防护。在64回合独立盲测与10随机种子全局28检验Holm–Bonferroni校正（FWER $\le 0.05$）下，安全默认档（$r=5$）实现100.0%周期业务达标（0/1,920失守，运动控制P99时延10.05 ms），将安全滤网改写率由82.30%腰斩至39.03%（强化学习自主率升至79.15%），在异步交付（+5.76个百分点）与三类非平稳无线冲击均值（+3.70个百分点）双轴上同时显著优于等样本预算零阶进化策略CEM-ES，异步交付领先3GPP静态配置授权基线+21.00个百分点；效率优先档（$r=3$）异步交付进一步提升至77.26%。逐比特等价实时推理核在纯Python单核下实现16终端（186.0 $\mu$s）与32终端（267.9 $\mu$s）P99决策时延，均严格满足500 $\mu$s PDCCH时隙约束（较同前端精确分支定界提速4.93倍），且支持零重训迁移至非对齐双跳TSN与多小区干扰场景。

**关键词**：6G-TSN；混合上行调度；虚拟队列；安全强化学习；因果信用归因；在线风险控制

---

## Virtual-Queue-Guided Safe Reinforcement Learning with Causal Credit Attribution for 6G-TSN Mixed-Uplink Scheduling

**Abstract**—In 6G-envisioned industrial wireless networks converged with Time-Sensitive Networking (TSN), base stations must allocate shared uplink radio and control resources under strictly causal, delayed observations to enforce stringent finite-horizon end-to-end Service Level Agreements (SLAs) for periodic control streams while maximizing timely delivery and worst-user fairness for asynchronous monitoring traffic. Directly applying standard Safe Reinforcement Learning (Safe-RL) exposes two coupled failure modes: first, cross-domain air-interface decoding and TSN gate settlement delays introduce 38.4% cross-batch reward mis-attribution under naive settlement-time credit assignment, degenerating the learned policy into heavy runtime filter dependence (82.3% batch overrides and 58.6% RL autonomy at the zero-slip operating point); second, fixed Lyapunov tradeoffs and unbounded neural utilities fail to remain zero-tax under nominal loads while surviving abrupt radio impairments. To address both limitations, we propose a decoupled framework uniting Causal Parent-Grant Constrained Proximal Policy Optimization (CPG-CPPO) with two-channel online risk control (OARC-DynV and Lex-BBF). During offline training without deployment filtering, CPG-CPPO back-attributes delayed network-side TSN translator (NW-TT) asynchronous completion rewards to exact parent grant batches and periodic miss costs to deadline-window skipped batches with zero undiscounted conservation error, reducing cross-batch mis-attribution to 0.0% and improving per-step action–reward alignment by 83.2%. At deployment, a 225-parameter (3.26 KB) permutation-equivariant bounded-utility virtual-queue actor is modulated by an exact quadratic-root Freedman–Bernstein link-hazard test and bidirectional HARQ RTT tracker that compress the protected-flow dominance threshold by 10.82$\times$ under wireless shocks with 0.00 pp nominal tax, complemented by a discrete-time lexicographic budget-barrier filter (Lex-BBF). Across 10 random seeds on a 64-episode blind test split under Global 28-Test Holm–Bonferroni control (FWER $\le 0.05$), our default operating point ($r=5$) achieves 100.0% in-distribution SLA satisfaction (0/1,920 slips, 10.05 ms motion-control P99 latency), halves filter overrides from 82.30% to 39.03% (raising RL autonomy to 79.15%), significantly outperforms equal-budget zero-order CEM-ES on both asynchronous delivery (+5.76 pp) and three-stress robustness (+3.70 pp), and surpasses 3GPP Configured Grant Type-1 by +21.00 pp in asynchronous delivery. A bit-exact fast kernel executes in 186.0 $\mu$s (16 UEs) and 267.9 $\mu$s (32 UEs) P99 in pure Python (4.93$\times$ faster than exact branch-and-bound), transferring without retraining to unaligned two-hop TSN, multi-cell interference, and 20–32 UE cells.

**Index Terms**—6G-TSN, mixed-uplink scheduling, virtual queue, safe reinforcement learning, causal credit attribution, online risk control.

---

## 1 引言

智能制造、柔性产线与自主移动机器人协同作业对工业无线通信提出了确定性低时延与高可靠传输的双重诉求，推动第五代增强移动通信（5G-Advanced）向面向6G的无线—时间敏感网络（6G-TSN）深度融合架构演进[1],[2]。在典型工业上行接入单元中，周期性运动控制（PLC）、周期性机器视觉检测与事件触发型异步状态监测三类异构业务共享同一小区的上行物理资源块（PRB）与物理下行控制信道（PDCCH）授权数，经空口传输、混合自动重传请求（HARQ）差错恢复及网络侧TSN转换器（NW-TT）汇聚后，由IEEE 802.1Qbv时间感知整形器（TAS）按周期门控列表放行至工业以太网主干[3]。

与传统单域无线资源分配不同，6G-TSN工业混合上行调度面临三类强耦合约束：（1）**跨域时序与门控相位耦合**——同一5 ms时分双工（TDD）帧周期内较早的上行时隙（$\text{U}_0$）经解码转发后可赶上紧邻的TAS开放窗口，而较晚的上行时隙（$\text{U}_1$）则可能错过当期门控并被迫等待下一5 ms周期，对紧期限周期流造成额外端到端时延跳变；（2）**严格因果可观测性与多环节反馈滞后**——基站在每个授权定案时刻仅掌握滞后至少一个批次的信道质量指示（CQI）、缓存状态报告（BSR）以及已在NW-TT完成结算的历史交付状态，既无法预知终端私有缓存中的新到达报文，也无法预知当前发射的信道译码成败；（3）**有限时域窄预算保护与非平稳无线冲击**——关键周期业务在有限作业时长内仅容忍极少数失期（如运动控制5 s作业仅允许失期不超过5次），在突发误块率（BLER）抬升、外环链路自适应（OLLA）失配或在线服务等级协议（SLA）动态收紧时极易突破违约预算。

围绕工业无线—TSN调度，国内外学者已开展四类代表性探索，但在严格因果异构混合上行条件下仍存在显著缺口：
1. **标准静态预留与混合规则方法**：3GPP标准配置授权（CG Type-1）[1]及面向5G-TSN透明桥接的静态—动态混合预留机制[9]能够稳妥守住标称周期业务时延，但将大量低负载空位静态锁定给周期流，在突发异步监测业务并存时导致严重的无线资源浪费与异步按期率塌陷。
2. **基于Lyapunov优化与队列紧迫度的经典启发式调度**：基于虚拟队列的漂移加惩罚算法（VQ-DPP）[4]与改进最大加权时延优先算法（M-LWDF）[5]在稳态长时域下具备良好理论性质，但难以联合刻画多授权分片传输、$\text{U}_0/\text{U}_1$跨TSN门控相位差异及异步最差终端公平竞争；即便在训练集上进行大范围网格参数寻优，其异步效率与非平稳抗冲击能力仍与学习类策略存在较大差距。
3. **面向无线—TSN的深度强化学习调度**：Zhao等[6]提出面向5G-TSN上行的联合流调度框架JointFlow，Kim等[7]设计了面向无线TSN动态环境的自适应学习调度器WISE，He等[8]构建了面向TSN流感知排表的DeepScheduler。然而，上述工作或依赖非因果队列观测与特定免授权竞争传输单元假设，或未显式计入PDCCH控制信道授权上限与跨批重传/门控结算滞后，难以直接迁移至严格因果的动态混合上行授权场景。
4. **通用安全强化学习（Safe-RL）框架**：近端策略优化拉格朗日法（PPO-Lag）[10]、奖励约束策略优化（RCPO）[11]及PID拉格朗日控制（PID-Lag）[13]为约束马尔可夫决策过程（CMDP）提供了通用求解范式。然而，我们在本文跨域上行环境中深入诊断发现，直接套用标准延迟结算CPPO面临两项根本性瓶颈：首先，异步完成经空口与TAS门控滞后1–2个决策批结算、周期失期滞后至截止期后结算，导致常规结算时刻奖励回传产生**38.4%**的跨批误归因，叠加训练早期对偶乘子积分饱和，最终学得的策略在零失守安全操作点下有**82.3%**的批次须由部署期安全滤网强行改写，强化学习真实自主决策率仅剩**58.6%**；其次，当采用固定权衡因子$V$或无界神经网络输出与虚拟队列直接叠加时，策略无法兼顾“标称零效率税”与“突发冲击快速护航”，且分布外特征放大易使神经效用淹没虚拟队列权重。

针对上述两大核心瓶颈，本文提出融合**因果父授权信用归因安全强化学习（CPG-CPPO）**与**训练—部署解耦双通道在线风控（OARC-DynV + Lex-BBF）**的虚拟队列引导调度框架。本文的主要贡献如下：
1. **提出面向跨域延迟反馈的因果父授权信用归因机制与有界效用虚拟队列策略**：构建严格保持无折现回报与代价守恒（误差为0）的异步父授权回溯与周期截止期跳过窗口回溯机制（命题2），将跨批误归因率由38.4%降至0.0%、将动作—奖励对齐相关性提升83.2%，并结合225参数（3.26 KB）置换等变有界效用虚拟队列策略网络（命题1），在零失守默认档将部署期安全滤网改写率由82.30%腰斩至39.03%，同时显著提升异步吞吐（+3.60个百分点）与最差终端公平性（+5.63个百分点）。
2. **设计训练—部署解耦的正交双通道在线风控体系**：训练期关闭部署屏障以消除策略风险补偿依赖，部署期并行启用两路职责正交的低开销风控通道——基于精确二次求根Freedman–Bernstein检验（命题3）与双向滑窗HARQ往返时延的非对称动态$V(t)$校准器（标称效率税为0.00个百分点，无线冲击下将虚拟队列支配阈值压缩10.82倍，精准唤醒322$\times$–629$\times$），以及离散时间词典序随机预算屏障滤波器Lex-BBF（命题4，实现确定性非抢占并给出显式二项尾部随机非不变性界）。
3. **完成严格独立盲测确证与全规模亚500 $\mu$s实时验证**：在64回合独立盲测、10随机种子与跨族全局28检验Holm–Bonferroni校正（FWER $\le 0.05$）下，安全默认档（$r=5$）以零失守双轴显著优于等预算零阶CEM-ES与网格调优规则，效率档（$r=3$）异步交付达77.26%；构造逐比特等价快速推理核，在纯Python单核上对16与32终端分别实现186.0 $\mu$s与267.9 $\mu$s的P99时延（较同前端精确分支定界提速4.93倍），并验证了在非对齐双跳TSN、多小区干扰与20–32终端规模下的零重训泛化能力。

---

## 2 系统模型与约束优化建模

> **建模范围与研究抽象界定**：本文面向6G确定性工业无线—TSN上行演进愿景，依据3GPP TR 38.901工业室内工厂信道[15]、TS 38.214调制编码表[3]、TS 22.104典型垂直行业混合业务[12]及IEEE 802.1Qbv周期门控机制[2]，构建MAC与调度层离散时间严格因果抽象模型。该模型旨在刻画无线动态授权、HARQ恢复滞后与TSN离散门控之间的跨域耦合，不宣称构成完整链路级物理层仿真或全协议栈802.1Qbv/Qbu/Qci硬件测试床。

### 2.1 网络拓扑、5 ms TDD空口资源与时变信道模型

考虑单个工业微小区基站服务终端集合$\mathcal{U} = \mathcal{U}_{\mathrm{prot}} \cup \mathcal{U}_{\mathrm{async}}$（$|\mathcal{U}|=N$，标称$N=16$，扩展至$N\in\{20,24,32\}$），其中$\mathcal{U}_{\mathrm{prot}} = \mathcal{U}_{\mathrm{plc}} \cup \mathcal{U}_{\mathrm{vis}}$为受保护周期业务终端集合，$\mathcal{U}_{\mathrm{async}}$为异步事件监测终端集合。系统工作于4 GHz工业频段，子载波间隔30 kHz（单时隙时长$T_{\mathrm{slot}}=0.5\text{ ms}$），标称带宽20 MHz对应每上行时隙$W_{\max}=51$个PRB。

无线帧采用周期$T_{\mathrm{cyc}}=5\text{ ms}$的TDD配比（`DDDDDDDSUU`，如图1(a)所示）。在第$b\in\{0,\dots,B-1\}$个调度批次内，下行与特殊时隙占据$[5b,\; 5b+4.0)\text{ ms}$，两个上行时隙$\text{U}_0$（$p=0$）与$\text{U}_1$（$p=1$）分别起始于$t_{b,0}=5b+4.0\text{ ms}$与$t_{b,1}=5b+4.5\text{ ms}$。基站必须在批次偏移$t_{\mathrm{cut},b}=5b+0.5\text{ ms}$处完成本批PDCCH授权定案，决策耗时须严控于单时隙$500\,\mu\text{s}$以内。受16控制信道单元（每授权占用4 CCE）限制，每批至多发放$G_{\max}=4$个动态授权，每上行时隙至多容纳$G_{\mathrm{slot}}=2$个频分多址终端，记本批授权集合为$a_b \subseteq \mathcal{U}\times\{0,1\}$。

终端$u$位于距基站$d_u\in[20,68]\text{ m}$处，遵循3GPP TR 38.901 InF-DH非视距路损模型[15]与部分功率控制。各批次瞬时信干噪比（SINR）服从时间相关一阶Gauss–Markov过程：
$$\gamma_u(b) = \bar{\gamma}_u + \sigma_s z_u(b), \qquad z_u(b) = \rho z_u(b-1) + \sqrt{1-\rho^2}\,\xi_u(b), \tag{1}$$
其中$\bar{\gamma}_u$为大尺度平均SINR，$\sigma_s=4.2\text{ dB}$，$\rho=0.85$，$\xi_u(b)\sim\mathcal{N}(0,1)$。实际调制编码索引$m_u^{\mathrm{act}}(b)$由$\gamma_u(b)$按TS 38.214 MCS表1[3]量化得到，而基站在$t_{\mathrm{cut},b}$仅能获知滞后1批的公开SRS/CQI索引$m_u^{\mathrm{pub}}(b)=m_u^{\mathrm{act}}(\max(0,b-1))$。分配$w\in\{1,\dots,W_{\max}\}$个PRB可承载的净IP字节容量记为$C(m_u^{\mathrm{pub}}(b), w)$（扣除16 B传输块头开销）。若发生链路失配，初传误块率受失配因子$\eta_{\mathrm{mis}}\in\{1.6,\,1.0,\,0.85\}$（对应实际MCS低于、等于或高于公开MCS）调节；译码失败的传输块进入HARQ重传队列（最多$A_{\max}=4$次尝试），第$a$次尝试的残余误块率采用类Chase合并独立衰减抽象：
$$p_{\mathrm{bler}}^{(a)}(u,b) = \min\!\bigl(0.45,\; b_0\,\eta_{\mathrm{mis}}(u,b)\bigr)\cdot \gamma_{\mathrm{retx}}^{a-1}, \tag{2}$$
标称参数取$b_0=0.10,\; \gamma_{\mathrm{retx}}=0.25$。译码ACK/NACK及随路BSR经因果反馈时延到达基站后方可更新公开台账。

### 2.2 异构混合流模型与IEEE 802.1Qbv TAS跨域耦合

依据3GPP TS 22.104[12]与工业现场典型混合负载，小区内三类上行业务参数如表1所示。对终端$u$的第$k$条完整应用层消息（生成时刻$t_{u,k}^{\mathrm{born}}$，端到端截止期限$t_{u,k}^{\mathrm{due}} = t_{u,k}^{\mathrm{born}} + D_u^{\max}$），其所有空口分片在无线侧成功译码并重组完毕后，经固定转发时延$T_{\mathrm{fwd}}=0.5\text{ ms}$进入NW-TT出口，接入速率$R_{\mathrm{tsn}}=100\text{ Mbit/s}$的共享工业以太网端口。该端口运行周期$T_{\mathrm{tas}}=5\text{ ms}$的IEEE 802.1Qbv TAS门控，无线专用开放窗口为$[5n+0.10,\; 5n+0.42)\text{ ms}$（宽$320\,\mu\text{s}$，单周期线速容量$4\,000\text{ B}$）。

记消息所有以太网帧离开TAS出口的完成时刻为$t_{u,k}^{\mathrm{egress}}$，其端到端交付时延与按期指示分别定义为：
$$D_{u,k} = t_{u,k}^{\mathrm{egress}} - t_{u,k}^{\mathrm{born}}, \qquad Y_{u,k} = \mathbb{I}\!\left[t_{u,k}^{\mathrm{egress}} > t_{u,k}^{\mathrm{due}}\right] \in \{0, 1\}. \tag{3}$$
由此在图1(a)中形成显著的空口—TSN相位耦合：若终端在$\text{U}_0$（$+4.0\text{ ms}$）完成最后分片，报文于$+4.5\text{ ms}$抵达网桥并落入紧邻的下一个TAS窗（$+5.10\text{ ms}$）放行；若改授$\text{U}_1$（$+4.5\text{ ms}$），报文抵达于$+5.0\text{ ms}$，一旦因排队拥塞或紧期限窗口受限错过当期门控，将被迫顺延整整一个$5\text{ ms}$周期，直接导致15 ms期限的运动控制流超时。

**表1 面向6G-TSN混合上行系统核心建模与仿真参数**

| 参数类别 | 参数名称 | 标称取值 / 配置 | 依据来源 |
|---|---|---|---|
| **无线帧与资源** | 载波频率 / 子载波间隔 / 带宽 | 4 GHz / 30 kHz / 20 MHz ($W_{\max}=51$ PRB) | 3GPP TS 38.211 / 38.214 |
| | TDD周期与配比 / 定案截断 | 5 ms (`DDDDDDDSUU`) / $t_{\mathrm{cut}}=+0.5\text{ ms}$ | 3GPP Rel-19/20 工业TDD |
| | 上行时隙与PDCCH授权预算 | $\text{U}_0(+4.0\text{ ms}),\;\text{U}_1(+4.5\text{ ms})$；16 CCE ($G_{\max}=4,\;G_{\mathrm{slot}}=2$) | 3GPP TS 38.213 |
| **信道与HARQ** | 路损与阴影 / 时间相关系数 | InF-DH NLOS ($d_u\in[20,68]\text{ m}$)，$\sigma_s=4.2\text{ dB}$，$\rho=0.85$ | 3GPP TR 38.901 |
| | 标称初传BLER / 重传衰减 / 反馈滞后 | $b_0=0.10$ / $\gamma_{\mathrm{retx}}=0.25$ ($A_{\max}=4$) / 1批因果CQI滞后 | 3GPP TS 38.321 抽象 |
| **混合上行业务** | 运动控制流（4终端，受保护） | 周期20 ms，负载100 B，期限15 ms，SLA $\tau_u=0.98$ ($B_u=5$) | 3GPP TS 22.104 |
| | 视觉检测流（4终端，受保护） | 周期40 ms，负载1000 B（多批分片），期限30 ms，SLA $\tau_u=0.90$ ($B_u=12$) | 3GPP TS 22.104 |
| | 异步监测流（8终端，非受保护） | 到达间隔$\mathcal{U}[20,50]\text{ ms}$，负载$\{200,400\}\text{ B}$，软期限$\{15,20\}\text{ ms}$ | 工业监测混合负载[9] |
| **TSN出口网桥** | 链路速率 / TAS周期与门控窗 | 100 Mbit/s / 5 ms周期，$[+0.10,+0.42)\text{ ms}$ ($320\,\mu\text{s}$, 4000 B) | IEEE 802.1Qbv |
| **作业与迁移规模** | 标称作业时长 / 扩展小区规模 | 5 s（1000批，双向恢复10 s） / 20 UE (20 MHz)、24 UE (30 MHz)、32 UE (40 MHz) | 有限时域作业与零重训迁移 |

![图1：6G-TSN 5 ms TDD空口时隙与IEEE 802.1Qbv TAS周期门控跨域耦合及解耦架构](figures_cn/fig1_system_model_and_architecture.svg)

### 2.3 严格因果约束优化问题与有限时域CMDP转化

在总长为$B$个批次的有限作业周期内，基站需在每个批次$b$仅基于严格因果公开信息集$\mathcal{F}_b$（所有时间戳满足$t_{\mathrm{pub}} < t_{\mathrm{cut},b}$）生成授权决策$a_b$与PRB宽度分配$\{w_{u,p}(b)\}$。记异步业务平均按期率$\bar{R}_{\mathrm{async}} = \frac{1}{|\mathcal{U}_{\mathrm{async}}|}\sum_{u\in\mathcal{U}_{\mathrm{async}}}\frac{1}{K_u}\sum_{k=1}^{K_u}(1-Y_{u,k})$，最差异步终端按期率$R_{\mathrm{async}}^{\min} = \min_{u\in\mathcal{U}_{\mathrm{async}}}\frac{1}{K_u}\sum_{k=1}^{K_u}(1-Y_{u,k})$，则有限时域跨域调度优化问题$\mathcal{P}_1$可形式化为：
$$\begin{aligned}
\mathcal{P}_1:\quad & \max_{\{\pi_b\}_{b=0}^{B-1}} \; \mathbb{E}\!\left[(1-\omega)\bar{R}_{\mathrm{async}} + \omega R_{\mathrm{async}}^{\min}\right] \\
\text{s.t.}\quad & \text{(C1)}\;\; \sum_{k=1}^{N_u} Y_{u,k} \le B_u = \lfloor N_u(1-\tau_u)\rfloor, \quad \forall u\in\mathcal{U}_{\mathrm{prot}}, \\
& \text{(C2)}\;\; \sum_{(u,p)\in a_b} \mathbb{I}[p=j]\,w_{u,p}(b) \le W_{\max}, \quad \forall j\in\{0,1\},\;\forall b, \\
& \text{(C3)}\;\; |a_b| \le G_{\max},\quad \sum_{(u,p)\in a_b}\mathbb{I}[p=j] \le G_{\mathrm{slot}}, \quad \forall j\in\{0,1\},\;\forall b, \\
& \text{(C4)}\;\; a_b \text{ 关于因果信息域 } \mathcal{F}_b \text{ 可测},\quad \forall b.
\end{aligned} \tag{4}$$

由于(C1)为长跨度离散随机路径约束且系统动力学在无线衰落与异步到达下高度耦合，直接离线求解$\mathcal{P}_1$不可行。为此，针对每个受保护周期终端$u\in\mathcal{U}_{\mathrm{prot}}$，为弥补有限作业周期$N_u$的二项抽样方差，构造单侧安全缓冲失期率$\varepsilon_u^{\mathrm{buf}} = 1 - \min\bigl(0.998,\; \tau_u + \kappa\sqrt{\tau_u(1-\tau_u)/N_{\mathrm{ref},u}}\bigr)$（取$\kappa=1.28$对应90%单侧分位），并严格依据公开已结算周期计数$C_u^{\mathrm{pub}}(b)$与失期计数$M_u^{\mathrm{pub}}(b)$维护因果安全虚拟队列：
$$Q_u^{\mathrm{buf}}(b+1) = \max\!\Bigl(0,\; Q_u^{\mathrm{buf}}(b) + \Delta M_u^{\mathrm{pub}}(b) - \varepsilon_u^{\mathrm{buf}}\Delta C_u^{\mathrm{pub}}(b)\Bigr). \tag{5}$$
同时，为每个异步终端维护因果饥饿虚拟队列$Q_u^{\mathrm{starv}}(b)\in[0,8]$（公开有缓存但本批未获授时递增$0.25$，按期经NW-TT放行时递减$0.85$）。在此基础上，将$\mathcal{P}_1$转化为有限时域约束马尔可夫决策过程$\langle\mathcal{S},\mathcal{A},\mathcal{P},r,c,\gamma\rangle$，以逐批奖励$r_b$引导异步效率与最差终端公平，以逐批代价$c_b$约束保护流周期失期与虚拟队列正向漂移。

---

## 3 虚拟队列引导的因果信用安全强化学习与双通道风控

如图1(b)所示，本文框架将策略学习与非平稳风控严格解耦为两个阶段：离线训练阶段在**关闭部署期安全屏障**的条件下，采用CPG-CPPO优化轻量化置换等变虚拟队列策略网络，确保策略从根本上学会跨业务让渡而不产生风险补偿依赖；在线部署阶段冻结网络权重，由正交双通道风控（OARC-DynV与Lex-BBF）在标称零效率税的前提下处理无线突发恶化与SLA收紧。

### 3.1 置换等变有界效用虚拟队列策略网络与支配性质

为保证策略对终端编号置换等变、可零重训迁移至任意小区规模$N$且在线复杂度仅随符合资格终端数$N_{\mathrm{elig}}$线性增长，所有终端共享同一个轻量级单隐藏层多层感知机$f_\theta:\mathbb{R}^{18}\to\mathbb{R}^3$（结构$18\to 10(\tanh)\to 3$，加2个经$\mathrm{softplus}(\cdot)$非负化的全局可学习权重$w_{\mathrm{PRB}}, w_{\mathrm{vq}}$，总计仅**225个可学习参数、静态存储3.26 KB**）。对每个因果公开需求大于0的终端$u$，提取18维归一化因果特征向量$\mathbf{x}_{u,b}\in\mathbb{R}^{18}$，依次编码：业务类别独热指示（3维）、估计需求字节与剩余期限（2维）、公开MCS与相对长期均值衰落（2维）、单槽可完成标志与容量需求比（2维）、分片已完成进度与重传标志（2维）、四个TSN门控与跨批悬崖因果标志（4维）、截断安全虚拟队列$\min(2.5, Q_u^{\mathrm{buf}})$（1维）、受保护压力门控的异步饥饿度$\tanh(Q_u^{\mathrm{starv}}/2)/(1+3\max_{j\in\mathcal{U}_{\mathrm{prot}}}Q_j^{\mathrm{buf}})$（1维）以及经小区授权容量归一化后的并发拥塞度（1维）。

网络输出对数几率$(\ell_{u,0},\ell_{u,1},\ell_{u,\mathrm{skip}})=f_\theta(\mathbf{x}_{u,b})$，令相对放弃优势$\Delta\ell_{u,p}=\ell_{u,p}-\ell_{u,\mathrm{skip}}$。传统将网络输出直接叠加至虚拟队列的做法在分布外特征下极易引发效用幅值失控；为此，引入**非对称有界效用映射**与**非截断TSN门控相位加权虚拟队列得分**：
$$\tilde{u}_{u,p}(t) = V_u(t)\tanh\!\left(\frac{\Delta\ell_{u,p}}{V_u(t)}\right), \qquad V_u(t) = \begin{cases} V_{\max}, & u\in\mathcal{U}_{\mathrm{prot}}\land \Delta\ell_{u,p}\ge 0, \\ V(t)\in[V_{\min},V_{\max}], & \text{其他，} \end{cases} \tag{6}$$
$$S_{u,p}(t) = \tilde{u}_{u,p}(t)\,(0.35 + 0.65 f_{u,p}) - w_{\mathrm{PRB}}\frac{w_{u,p}}{W_{\max}} + \mathbb{I}[u\in\mathcal{U}_{\mathrm{prot}}\land\text{可完成}]\,w_{\mathrm{vq}}\,g_{u,p}\,Q_u^{\mathrm{buf}}(t), \tag{7}$$
其中$f_{u,p}=\min(1,\,C(m_u^{\mathrm{pub}},w_{u,p})/\hat{B}_u)\in(0,1]$为当前授权可完成的需求比例；TSN门控相位加权系数$g_{u,p}$在单槽可完成时取$g_{u,0}=1.0$，若仅$\text{U}_0$可赶上截止期前TAS门控则$g_{u,1}=0$，否则$g_{u,1}=0.70$（需多批分片时因无法赶上当期门控而优先鼓励$\text{U}_1$，取$g_{u,1}=1.0,\;g_{u,0}=0.85$）。

**命题1（有界效用非对称虚拟队列支配界）**：设受保护终端$u\in\mathcal{U}_{\mathrm{prot}}$在时隙$p$上因果可完成且$g_{u,p}>0$，$v\in\mathcal{U}_{\mathrm{async}}$为任意符合资格的异步监测终端。只要安全虚拟队列满足
$$Q_u^{\mathrm{buf}}(t) > Q_{\mathrm{dom}}(t, g_{u,p}) := \frac{2V(t) + w_{\mathrm{PRB}}}{w_{\mathrm{vq}}\,g_{u,p}}, \tag{8}$$
（且当$\Delta\ell_{u,p}\ge 0$时进一步收紧至$\frac{V(t)+w_{\mathrm{PRB}}}{w_{\mathrm{vq}}\,g_{u,p}}$），则无论神经网络输出对数几率$\Delta\ell$幅值多大，恒有$S_{u,p}(t) > S_{v,p'}(t)$。

*证明*：对任意异步终端$v$，因$|\tanh(\cdot)|<1$、$0.35+0.65f_{v,p'}\le 1$且$w_{\mathrm{PRB}}\ge 0$，由式(6)–(7)知$S_{v,p'}(t) < V(t)$。对受保护终端$u$，因$\tilde{u}_{u,p}(t) > -V(t)$且$w_{u,p}/W_{\max}\le 1$，有$S_{u,p}(t) > -V(t) - w_{\mathrm{PRB}} + w_{\mathrm{vq}}g_{u,p}Q_u^{\mathrm{buf}}(t)$（若$\Delta\ell_{u,p}\ge 0$，则$\tilde{u}_{u,p}(t)\ge 0$，下界收紧为$-w_{\mathrm{PRB}} + w_{\mathrm{vq}}g_{u,p}Q_u^{\mathrm{buf}}(t)$）。令$S_{u,p}(t)$下界大于$S_{v,p'}(t)$上界$V(t)$，即得式(8)。$\square$

命题1给出清晰物理含义：非对称设计仅在链路风险升高时压缩异步效用与负向保护效用的上界$V(t)$，而不压制正向保护效用（保留$V_{\max}$），使保护流支配阈值$Q_{\mathrm{dom}}$按$V(t)$近似线性收缩逾10倍。

### 3.2 因果父授权信用归因约束策略优化（CPG-CPPO）

在常规CMDP轨迹采集中，第$t$步采取顺序无放回采样授权$a_t$后，异步报文经空口解码和TAS门控放行至NW-TT结算存在$\tau_{\mathrm{fb}}(e)\ge 1$批次滞后，周期流失期亦延后至截止期加反馈时延后方被公开观测。若按常规做法直接把结算事件记入最新转换批$t_s(e)$，则当$t_s(e)$授权了其他终端时，策略梯度会将奖励错误强化到无关动作上，同时对真正的父授权批施加$\gamma^{\tau_{\mathrm{fb}}(e)}$折扣衰减。

为此，CPG-CPPO在每回合轨迹收集期间仅利用严格因果历史维护两项轻量索引：（1）每个异步终端$u\in\mathcal{U}_{\mathrm{async}}$最近一次获得授权的转移索引$\tau_u^{\mathrm{grant}}\in\{0,\dots,t\}$；（2）每个受保护周期终端$u\in\mathcal{U}_{\mathrm{prot}}$处于因果可完成状态但被当前策略跳过未授的最近至多3个转移窗口集合$\mathcal{H}_u^{\mathrm{skip}}$（队列长度3）。记回合内NW-TT按期交付的异步事件集合为$\mathcal{E}_{\mathrm{async}}$（单事件含公平拉升奖励$r_e^{\mathrm{async}}$），公开结算的周期失期事件集合为$\mathcal{E}_{\mathrm{miss}}$（单事件含预算归一化违约代价$c_m^{\mathrm{miss}} = w_{\mathrm{miss}}\Delta M_{u(m)}^{\mathrm{pub}}/B_{u(m)}$），CPG-Credit将逐批异步奖励与失期代价重构为：
$$\tilde{r}_t^{\mathrm{async}} = \sum_{e\in\mathcal{E}_{\mathrm{async}}} r_e^{\mathrm{async}}\,\mathbb{I}\!\left[t = \tau_{u(e)}^{\mathrm{grant}}(e)\right], \tag{9}$$
$$\tilde{c}_t^{\mathrm{miss}} = \sum_{m\in\mathcal{E}_{\mathrm{miss}}} c_m^{\mathrm{miss}} \left(\mathbb{I}[\mathcal{H}_{u(m)}^{\mathrm{skip}}\neq\emptyset]\sum_{j\in\mathcal{H}_{u(m)}^{\mathrm{skip}}}\alpha_j\,\mathbb{I}[t=j] + \mathbb{I}[\mathcal{H}_{u(m)}^{\mathrm{skip}}=\emptyset]\,\mathbb{I}[t=t_s(m)]\right), \tag{10}$$
其中近因归一化权重$\alpha_j > 0$满足$\sum_{j\in\mathcal{H}_u^{\mathrm{skip}}}\alpha_j = 1$（按时间由近及远取比例$0.5:0.3:0.2$；若$\mathcal{H}_u^{\mathrm{skip}}=\emptyset$说明该周期全程均已授权、失期源于不可约无线误块，则代价保留于结算批$t_s(m)$）。此外，每隔100批（500 ms）按当前已结算最差异步终端按期率叠加阶段性公平塑形奖励，以消除长回合末步折扣衰减对早中期公平梯度的抹平效应。

**命题2（CPG-Credit无折现守恒与跨批误归因消除）**：在任意回合轨迹$\tau$上（除显式500 ms阶段公平塑形外），式(9)–(10)严格保持无折现异步总回报与周期违约总代价守恒：
$$\sum_{t=0}^{T-1} \tilde{r}_t^{\mathrm{async}} = \sum_{t=0}^{T-1} r_t^{\mathrm{async,naive}}, \qquad \sum_{t=0}^{T-1} \tilde{c}_t^{\mathrm{miss}} = \sum_{t=0}^{T-1} c_t^{\mathrm{miss,naive}}. \tag{11}$$
同时，记常规结算归因的跨批误归因率为$p_{\mathrm{mis}}:=\mathbb{P}(u(e)\notin a_{t_s(e)})$，CPG-Credit将跨终端异步奖励误归因率由$p_{\mathrm{mis}}$严格降至$0.00\%$，并恢复父授权批处的单位即时权重（$1.00$相较常规的$\gamma^{\tau_{\mathrm{fb}}}$）。

*证明*：对任意异步事件$e\in\mathcal{E}_{\mathrm{async}}$，其唯一父索引$\tau_{u(e)}^{\mathrm{grant}}(e)\in\{0,\dots,T-1\}$满足$\sum_{t=0}^{T-1}\mathbb{I}[t=\tau_{u(e)}^{\mathrm{grant}}(e)]=1$（偶发无前置授权的边界残余统一归并至末步$T-1$）；对任意周期失期事件$m\in\mathcal{E}_{\mathrm{miss}}$，无论$\mathcal{H}_{u(m)}^{\mathrm{skip}}$是否为空，权重总和均严格等于$1$。交换有限求和次序即得式(11)。进一步，由父索引定义必有$u(e)\in a_{\tau_{u(e)}^{\mathrm{grant}}(e)}$，故跨终端误归因概率严格为$0$。$\square$

**双GAE裁剪约束策略优化与抗饱和PID乘子更新**：训练端配置共享16维小区级因果状态特征的两个独立价值网络$V_{\phi_r}(s_t)$与$V_{\phi_c}(s_t)$（均采用因果滑动均值/标准差目标归一化与Huber损失$\delta=2.0$以抑制偶发失期脉冲梯度的方差膨胀），按折扣因子$\gamma=0.97$、平滑系数$\lambda_{\mathrm{gae}}=0.94$分别估计奖励优势$\hat{A}_t^r$与代价优势$\hat{A}_t^c$。为防止价值网络收敛后$\mathrm{std}(\hat{A}_t^c)$过小导致代价梯度剧烈振荡，对代价优势归一化施加经标定的标准差下限$\sigma_{\min}=0.18$，构造拉格朗日复合优势$\hat{A}_t^{\mathrm{lag}} = \hat{A}_t^r - \lambda_k \hat{A}_t^c$，以标准裁剪PPO代理目标更新策略参数$\theta$：
$$\mathcal{L}^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\bigl(\rho_t(\theta)\hat{A}_t^{\mathrm{lag}},\;\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t^{\mathrm{lag}}\bigr)\right] + c_{\mathrm{ent}}\mathcal{H}(\pi_\theta), \tag{12}$$
并采用精确非负Schulman $k_3$近似KL散度$\hat{D}_{k_3} = \hat{\mathbb{E}}[(\rho_t-1)-\ln\rho_t] > \delta_{\mathrm{kl}}$实施小批量早停。为解决常规PID-Lagrangian在训练早期违约高发期积分项过度累积导致乘子长期锁死上限的问题，对偶乘子$\lambda_k$采用可行域指数抗饱和衰减更新[13]：
$$I_{k+1} = \begin{cases} \min(I_{\max},\; I_k + e_k), & e_k > 0, \\ \beta_{\mathrm{dec}} I_k, & e_k \le 0, \end{cases} \qquad \lambda_{k+1} = \mathrm{clip}_{[\lambda_{\min},\lambda_{\max}]}\!\bigl(\lambda_0 + K_p e_k + K_i I_{k+1} + K_d \max(0, e_k - e_{k-1})\bigr), \tag{13}$$
其中$e_k$为迭代$k$的滑动平均约束违约误差，$\beta_{\mathrm{dec}}=0.965$使策略进入可行域后积分记忆平滑释放。

### 3.3 训练—部署解耦的正交双通道在线风控

**通道一：精确二次Freedman–Bernstein动态权衡校准（OARC-DynV）**：在在线运行阶段，校准器仅读取因果已结算的传输块数$d$与NACK数$d_{\mathrm{nack}}$，采用闭式几何级数批量EWMA递推（遗忘因子$\lambda_b=0.993$，先验权重$w_0=40$，标称BLER目标$b_0=0.10$）：
$$W_1 \leftarrow \lambda_b^d W_1 + \frac{1-\lambda_b^d}{1-\lambda_b}, \quad W_{\mathrm{obs},2} \leftarrow \lambda_b^{2d} W_{\mathrm{obs},2} + \frac{1-\lambda_b^{2d}}{1-\lambda_b^2}, \quad S_{\mathrm{nack}} \leftarrow \lambda_b^d S_{\mathrm{nack}} + \frac{d_{\mathrm{nack}}}{d}\frac{1-\lambda_b^d}{1-\lambda_b}, \tag{14}$$
得到当前折扣BLER估计$\hat{b}_m = S_{\mathrm{nack}}/W_1$，并同步维护长度16的双向滑动窗口以追踪最新因果HARQ反馈往返时延$\widehat{\mathrm{RTT}}_b$（可实现单报告冲击感知与故障恢复后的确定性复位）。

**命题3（精确二次求根加权Freedman–Bernstein原假设检验）**：在理想逐点原假设$H_0:\mathbb{P}(I_j=1\mid\mathcal{F}_{j-1})\le b_0\le 0.5$下，令条件方差上界$\nu_{H_0}=(W_{\mathrm{obs},2}/W_1^2)b_0(1-b_0)$、单步幅值界$M_{H_0}=(1-b_0)/W_1$及$L=\ln(1/\delta_{\mathrm{eb}})$，则精确二次正根
$$a^*(\nu_{H_0}, M_{H_0}, L) = \frac{M_{H_0}L}{3} + \sqrt{\left(\frac{M_{H_0}L}{3}\right)^2 + 2\nu_{H_0}L} \tag{15}$$
精确满足方程$\frac{(a^*)^2}{2(\nu_{H_0}+M_{H_0}a^*/3)}=L$，从而由Freedman鞅尾不等式[14]保证固定计数$m$下的单侧虚警上界$\mathbb{P}_{H_0}(\hat{b}_m > b_0 + a^*)\le\delta_{\mathrm{eb}}$（注：1批CQI滞后与固定$m$非任意时刻检验作为显式假设边界，虚警对标称效率的实际影响在独立盲测上直接核验）。

进一步结合辅助有限时域超额失期积分器（EMRI：$\theta_{u,k+1}=\mathrm{clip}_{[0,\theta_{\max}]}(\theta_{u,k}+\eta(Y_{u,k}-\varepsilon_{\mathrm{nom},u}))$，其在任意样本路径上满足确定性伸缩恒等式$\frac{1}{K}\sum_{k=1}^K Y_{u,k}=\varepsilon_{\mathrm{nom},u}+(\theta_{u,K}+\sum c_k-\sum s_k)/(\eta K)$，其中$c_k,s_k\ge 0$为上下界截断松弛，不宣称可交换保形预测保证），定义各保护终端综合在线风险度$\rho_u(t) = c_{\mathrm{emri}}\max(0,\theta_{u,k}-\theta_{\mathrm{db}}) + c_{\mathrm{bler}}\max(0,\hat{b}_m-b_0-a^*) + c_{\mathrm{fb}}\mathbb{I}[\widehat{\mathrm{RTT}}_b > 2.5\text{ ms}]$，并按式(16)连续调制有界效用上限：
$$V(t) = \max\!\left(V_{\min},\; \frac{V_{\max}}{1 + \gamma_v \max_{u\in\mathcal{U}_{\mathrm{prot}}}\rho_u(t)}\right), \tag{16}$$
默认参数取$V_{\max}=4.0,\; V_{\min}=0.35,\; \gamma_v=4.0$。标称工况下$\rho_u(t)=0$，故$V(t)\equiv V_{\max}$保持零效率税；一旦无线链路恶化触发检验，$V(t)$迅速下探至$V_{\min}$，按命题1将虚拟队列支配阈值压缩逾10倍。

**通道二：离散时间词典序随机预算屏障滤波器（Lex-BBF）**：针对在线SLA突然收紧等非链路失配，为每个受保护终端定义因果剩余失期预算屏障函数：
$$h_u(t) := B_u - M_u^{\mathrm{pub}}(t) \in \mathbb{Z}, \qquad \mathcal{C}_u := \{h_u(t)\ge 0\}, \qquad \mathcal{G}_u(r) := \{0 \le h_u(t) \le r\}. \tag{17}$$
结合基于4.30 ms精确因果门控可完成判定的时隙可行性筛选，对所有落入守卫区$\mathcal{G}_u(r)$且存在可行授权的受保护终端赋予词典序最高优先级（区内部优先紧急$\text{U}_0$、悬崖态$h_u=0$、最早截止期EDF及得分$S_{u,p}$），形成安全默认档（$r=5$）与效率优先档（$r=3$）双操作点。

**命题4（Lex-BBF确定性非抢占与二项随机非不变性界）**：（1）在任意批次$b$，只要保护终端$u$满足$h_u(b)\in\mathcal{G}_u(r)$且存在因果可完成、门控可行的剩余时频资源，Lex-BBF保证**不存在任何非关键异步终端可抢占$u$的授权**，从而将单步屏障下降概率$\mathbb{P}(h_u(b+1)=h_u(b)-1\mid\mathcal{F}_b)$严格最小化至物理信道不可约失期下限$p_{\mathrm{phy}}(u,b)$；（2）因无线物理误块满足$p_{\mathrm{phy}}>0$，系统不存在确定性前向不变性（$\mathbb{P}(h_u(B)\ge 0)\ne 1$）；若从剩余预算$h_u(b)=r$起后续$n_{\mathrm{rem}}$周期的条件物理失期率一致有界于$\bar{p}$，则残余回合违约概率受精确二项尾界制约：
$$\mathbb{P}\!\left(h_u(B) < 0 \mid \mathcal{F}_b\right) \le \mathbb{P}\!\left(\mathrm{Bin}(n_{\mathrm{rem}},\,\bar{p}) > r\right) = \sum_{k=r+1}^{n_{\mathrm{rem}}} \binom{n_{\mathrm{rem}}}{k}\bar{p}^k(1-\bar{p})^{n_{\mathrm{rem}}-k}. \tag{18}$$

*证明*：词典序键首位$\mathbb{I}[h_u(b)\in\mathcal{G}_u(r)\land\text{可行}]$对临界保护流恒取$1$、对所有异步流恒取$0$，贪心最大化在每次迭代中必先服务所有可行临界流直至容量耗尽，故非抢占性确定性成立；在非抢占条件下，若最后可行批次获得授权则仅当物理重传全部失败才发生失期（概率$p_{\mathrm{phy}}$），跳过则必然失期（概率$1$），故单步期望屏障降幅最小；对独立有界伯努利支配序列求和即得二项尾界式(18)。$\square$

### 3.4 完整算法流程与逐比特实时计算复杂度分析

完整离线训练与在线部署流程汇总于算法1。在线推理阶段，每个5 ms批次包含单遍因果特征提取与225参数MLP前向（复杂度$O(N_{\mathrm{elig}}(d_{\mathrm{in}}d_h + d_h d_{\mathrm{out}}))$）以及至多$G_{\max}$步贪心PRB分配（复杂度$O(G_{\max} N_{\mathrm{elig}})$）。为消除纯解释器环境下贪心循环内重复查表与重复计算$\tanh(\cdot)$的开销，本文设计逐比特等价快速内核：每批单次遍历即缓存所有符合资格终端的估计字节、公开MCS满槽宽度$w_{\mathrm{full}}$、展开左结合前向输出及满宽候选键，仅在剩余PRB低于$w_{\mathrm{full}}$的少数尾部步骤触发$O(1)$平台回退。对16与32终端小区，每批理论浮点运算量分别仅**7,040与14,080 FLOPs**，并配套零堆内存分配的ISO C99参考核便于基站DSP直接移植。

---

**算法1 虚拟队列引导的因果信用安全强化学习训练与解耦在线调度算法**

> **阶段一：离线训练（CPG-CPPO，部署屏障关闭 `r = -1`）**  
> **输入**：16终端训练集（3类分布内工况），总预算960回合（74迭代$\times$12回合 + 6次验证$\times$12回合），初始策略$\theta_0$、双评判家$\phi_r,\phi_c$、乘子$\lambda_0$。  
> **1.** **for** 迭代 $k = 0, 1, \dots, 73$ **do**  
> **2.** $\quad$ 以随机温度采样收集12回合因果轨迹；每批记录异步父授权索引$\tau_u^{\mathrm{grant}}$与保护流跳过窗口$\mathcal{H}_u^{\mathrm{skip}}$；  
> **3.** $\quad$ 按式(9)–(10)将滞后NW-TT异步完成奖励与周期失期代价精确回溯至父批与跳过窗，并叠加500 ms公平塑形；  
> **4.** $\quad$ 分别计算双GAE优势$\hat{A}_t^r$与带下限$\sigma_{\min}=0.18$归一化的$\hat{A}_t^c$，合成$\hat{A}_t^{\mathrm{lag}} = \hat{A}_t^r - \lambda_k \hat{A}_t^c$；  
> **5.** $\quad$ 经2轮16小批量优化式(12)更新$\theta$（触发$\hat{D}_{k_3} > \delta_{\mathrm{kl}}$早停），以Huber损失更新$\phi_r,\phi_c$；  
> **6.** $\quad$ 按式(13)执行可行域指数衰减抗饱和PID更新$\lambda_{k+1}$；定期在独立训练验证子集按词典序择优保存$\theta^*$。  
> **7.** **end for**  
> **输出**：冻结225参数策略权重$\theta^*$（3.26 KB）。
>
> **阶段二：在线实时调度（逐5 ms批次 $b$，严格因果 $\mathcal{F}_b$，选定档位 $r\in\{5, 3\}$）**  
> **8.** 依据$\mathcal{F}_b$按式(5)更新$Q_u^{\mathrm{buf}}(b)$，按式(14)–(16)执行Freedman–Bernstein检验与RTT滑窗更新得到$V(t)$；  
> **9.** 单遍扫描识别符合资格终端集合，预计算满槽PRB宽度$w_{\mathrm{full}}$、18维特征、有界效用$\tilde{u}_{u,p}$及得分$S_{u,p}$（式(6)–(7)）；  
> **10.** 按式(17)计算受保护终端屏障状态$h_u(b)$与守卫指示；执行至多$G_{\max}$步贪心词典序选优并按紧致PRB优先微调同槽顺序，输出授权$a_b$。

---

## 4 仿真验证与机理剖析

### 4.1 实验协议、对比基线与多重假设检验规范

所有学习类方法均**严格仅在16终端训练集（回合0–911）的3类分布内工况（标称InF、$-2\text{ dB}$恶劣杂波、时变漂移涌流）上训练**，统一锁定**960回合总交互预算**（888训练+72验证）与完全一致的225参数策略网络，严禁开发集或测试集泄漏。全部正式结论均在**完全未触碰的64回合独立盲测集**上跨**10个随机种子**统一结算；统计显著性检验采用两级聚类配对百分位Bootstrap（4,000次重采样，报告均值差、95%置信区间、配对效应量Cohen's $d_z$与逐回合胜/平/负计数），并对跨族全部28项检验实施**全局Holm–Bonferroni家族错误率控制（FWER $\le 0.05$）**。

测试工况覆盖四层：（1）3类分布内工况均值；（2）3类非饱和非平稳无线冲击（20%高BLER、OLLA外环失配冲击、10 s 28%突发BLER双向恢复，其均值记为**三类无线冲击均值**）；（3）**在线SLA收紧工况**（运动控制目标临时收紧至99%，$B_u=2$）；（4）零重训域外拓扑（PLC密度增加50%的高密混合、含$+2.08\text{ ms}$非对齐门控偏移与独立$\pm 15\,\mu\text{s}$ gPTP时钟抖动的双跳串联TSN、边缘终端突发$-4\text{ dB}$多小区同频干扰ICI）及20/24/32终端跨规模小区。

对比基线覆盖五类代表性方案：（1）**无因果归因CPPO**（去除CPG-Credit的常规延迟结算CPPO-PID-DualGAE，10种子，精准隔离信用归因净增益）；（2）**零阶进化策略CEM-ES**（同968回合预算的原对偶交叉熵策略搜索[16]，10种子）；（3）**离线双评判家策略**（消除回放池过期乘子的4步截断离线Safe-RL，5种子）；（4）**原生网格调优规则**（在训练集上经$16\times 120=1,920$回合大预算寻优并共享同款安全缓冲与Lex-BBF的`VQ-DPP`与`M-LWDF`）；（5）**标准化规则与精确最优参照**（3GPP Rel-16/18 `CG Type-1 + PF`及同前端精确分支定界求解器`Exact B&B`）。

### 4.2 主性能对比、双操作点权衡与非平稳动态响应

表2与图2(a)呈现了64回合独立盲测上的主性能对比与二维效率—鲁棒Pareto前沿，揭示出三项核心现象：
1. **安全默认档（$r=5$）实现零失守下的双轴统计确证胜出**：本文方法在分布内3工况下实现**100.0%全周期SLA达标（0/1,920失守，运动控制P99时延仅10.05 [10.04, 10.06] ms）**，同时取得**73.18%**异步按期率、**65.02%**最差异步终端按期率、**85.3%**三类无线冲击均值与**91.9%**在线SLA收紧达标率。在严格的全局28检验Holm校正下，该档位**双轴同时显著超越等预算CEM-ES**（异步交付**+5.76个百分点**，$d_z=+4.91$，64胜0平0负，$p_{\mathrm{Global}}<7\times 10^{-3}$；三类冲击均值**+3.70个百分点**，$p_{\mathrm{Global}}=0.045$），显著优于**无因果归因CPPO**（异步**+3.60个百分点**，$d_z=+3.15$，64/0/0，$p_{\mathrm{Global}}=0.011$；最差终端公平**+5.63个百分点**；三冲击持平略高85.3%对85.1%），并大幅压制120回合网格调优规则`M-LWDF`（+12.14 / +15.99个百分点）与`VQ-DPP`（+15.73 / +12.34个百分点，均$<7\times 10^{-3}$）。相较3GPP `CG Type-1`，本文异步交付大幅领先**+21.00个百分点**（64/0/0，$<7\times 10^{-3}$），三冲击均值亦高出4.53个百分点（85.3%对80.7%，但单向差值在全局28检验校正下为$p_{\mathrm{Global}}=0.129$，属正向趋势而非全局显著）。
2. **双操作点显式权衡与前沿整体外推**：将守卫阈值由$r=5$放宽至$r=3$，异步按期率进一步跃升至**77.26%**（领先`CEM-ES r=3` **+7.11个百分点**，64/0/0，$<7\times 10^{-3}$），最差终端公平达**69.94%**，三冲击均值达**78.9%**（优于无因果归因CPPO的76.2%与CEM-ES的75.6%），分布内失守次数较无因果归因版本减半（24/1,920降至13/1,920即0.68%，且全部严格为单帧超限、零视觉流失守），但仍略高于更为保守的`CEM-ES r=3`（6/1,920）。在$r\in\{2,3,4,5\}$全部4个匹配档位上，开启`OARC-DynV`相对同底座静态$V$均稳定带来**+3.28至+4.06个百分点**的三冲击全局显著增益（全部$p_{\mathrm{Global}}\le 0.018$）且标称效率税严格为**0.00个百分点**，将整条Pareto前沿显著向上外推。
3. **10 s双向冲击闭环动态响应机理**：图2(b)展示了本文默认档在10 s双向突发BLER（$10\%\to 28\%\to 10\%$，冲击区间$[2.0,5.0]\text{ s}$）下的真实在线状态轨迹。前2 s标称阶段，$\hat{b}_m$稳定处于检验阈值$b_0+a^*$下方，$V(t)$恒定于$4.0$零干扰运行；2.0 s突发冲击触发后约0.2 s内，$\hat{b}_m$即穿透精确二次求根阈值，$V(t)$瞬态压低至$V_{\min}=0.35$，立即将虚拟队列支配阈值压缩10.82倍以全力保全周期流；5.0 s冲击结束后，随折扣EWMA平滑回落至阈值下方，$V(t)$在无需人工干预下自动回升并完全复位至$4.0$，恢复全速异步调度。

**表2 64回合独立盲测主性能对比（10随机种子均值$\pm$标准差；等960回合样本预算；全局28检验Holm控制）**

| 调度方法（种子数） | 分布内达标（失守/总计） | 异步按期率 (%) | 最差异步终端 (%) | 运动控制P99 (ms) | 20% BLER (%) | OLLA冲击 (%) | 28%恢复 (%) | **三冲击均值 (%)** | SLA收紧 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **本文方法 $r=5$（默认）**(10) | **100.0% (0/1,920)** | **73.18$\pm$2.00** | **65.02$\pm$2.54** | **10.05** | **80.8** | 89.4 | 85.6 | **85.3$\pm$3.8** | **91.9** |
| **本文方法 $r=3$（效率）**(10) | 99.3% (13/1,920) | **77.26$\pm$2.33** | **69.94$\pm$2.31** | 14.60 | 63.0 | 89.8 | 83.9 | **78.9$\pm$4.2** | 90.8 |
| 无因果归因CPPO $r=5$ (10) | 100.0% (0/1,920) | 69.59$\pm$2.37 | 59.39$\pm$3.77 | 10.05 | 80.8 | 92.3 | 82.2 | 85.1$\pm$2.8 | 91.2 |
| 零阶CEM-ES $r=5$ (10) | 100.0% (0/1,920) | 67.43$\pm$0.85 | 60.28$\pm$1.97 | 10.05 | 80.0 | 78.3 | 86.4 | 81.6$\pm$3.8 | 91.2 |
| 离线双评判家策略 $r=5$ (5) | 99.4% (6/960) | 68.16$\pm$1.98 | 60.10$\pm$2.51 | 10.05 | 78.1 | 70.3 | 85.0 | 77.8$\pm$7.2 | 91.9 |
| 网格调优M-LWDF $r=5$ (1) | 100.0% (0/192) | 61.05 | 42.99 | 10.05 | 70.3 | 45.3 | 92.2 | 69.3 | 89.1 |
| 网格调优VQ-DPP $r=5$ (1) | 99.5% (1/192) | 57.45 | 42.31 | 10.05 | 76.6 | 56.2 | 85.9 | 72.9 | 87.5 |
| 3GPP CG Type-1 + PF (1) | 100.0% (0/192) | 52.18 | 42.19 | 10.05 | 75.0 | 76.6 | 90.6 | 80.7 | 92.2 |

![图2：等预算二维效率—鲁棒Pareto前沿与10 s非平稳BLER冲击闭环动态响应轨迹](figures_cn/fig2_pareto_frontier_and_dynamic_trajectory.svg)

### 4.3 因果信用归因机理与逐批反事实自主度审计

为从根源上辨明策略性能提升究竟源于强化学习自主决策还是部署期安全滤网的被动接管，本文在训练集上实证检验了命题2，并在盲测集上构造了逐比特同哈希的反事实审计器，同步记录每个批次开关风控通道前后的真实授权变化，结果如图3所示。

在训练期9条代表性轨迹（覆盖3,380次异步按期完成与140次周期失期）上，CPG-Credit的无折现异步回报与周期违约代价守恒误差严格为**0.0**；常规延迟结算归因存在高达**38.4%**的跨批误归因，导致每批“异步授权数量与记入该批的异步奖励”皮尔逊相关系数仅$r=0.411$。引入父授权回溯与跳过窗口回溯（后者精准命中**81.4%**的周期失期父决策窗口，其余18.6%为已授权下的纯物理BLER失期）后，跨批误归因率降至**0.0%**，动作—奖励对齐相关性跃升至**$r=0.754$（相对提升+83.2%）**。

更准确的梯度信用直接改变了策略的运行时行为（图3(a)）：常规延迟结算CPPO在安全默认档（$r=5$）下因未能学出充分的周期自发保护，标称工况高达**82.3%**的批次被`Lex-BBF`强行改写（RL未改写授权比例仅**58.6%**）；而CPG-CPPO将`Lex-BBF`真实改写率腰斩至**39.0%**（终端集合级改写仅10.7%），将**RL自主率大幅拉升至79.2%**，在$r=3$档位下RL自主率更高达**98.3%**（屏障改写仅3.23%），真正实现“强化学习主导调度、安全屏障退居兜底纠偏”。图3(b)进一步证实了两路在线风控的严格正交性：标称工况下双通道几近休眠（`OARC-DynV`动作改变率仅0.12%）；面对20%高BLER与28%突发恢复等无线恶化，动态$V(t)$分别精准唤醒**322倍（38.68%）与120倍（14.36%）**而屏障仍保持低干预；面对在线SLA收紧，动态$V(t)$保持休眠（0.17%），由`Lex-BBF`定向接管（43.96%，**13.6倍**唤醒）。同时，在跨三类工况共计24,480个在线批次与27,964次临界可行机会中，命题4确定性非抢占违约数严格为**0**；式(18)二项尾界在10%/20%/30% BLER下分别预测单个运动控制终端违约概率为$0.0046\%$、$4.12\%$与$49.36\%$，与实测标称零失守、20% BLER约81%达标及30%极端BLER崩塌的物理极限高度吻合。

![图3：CPG-Credit因果信用归因增益、默认档自主度跃升与双通道正交反事实审计](figures_cn/fig3_credit_attribution_and_counterfactual.svg)

### 4.4 统一留一消融、分布外支配鲁棒性与超参敏感性

图4(a)在同一盲测切片上汇总了7项核心结构支柱的留一消融（附95%聚类Bootstrap置信区间）：移除`Lex-BBF`使在线SLA收紧达标率剧降**-21.4个百分点**、三冲击均值降**-11.4个百分点**；移除4.30 ms精确因果门控可行性判定使$r=3$三冲击降**-11.9个百分点**；移除虚拟队列（对比同预算无帽PID公平训练的`无VQ`对照）使标称异步交付暴跌**-9.0（$r=5$）/ -13.1（$r=3$）个百分点**（均$p_{\mathrm{Global}}<7\times 10^{-3}$），与此同时`无VQ`保持更高的三冲击锚点（90.9%对比85.3%），清晰界定了**虚拟队列的核心职责是释放异步效率与最差终端公平杠杆，再由动态$V(t)$正交修复冲击敞口**；移除动态$V(t)$使三冲击降**-4.1个百分点**（$p_{\mathrm{Global}}=0.011$）；移除辅助积分器`EMRI`在OLLA上仅造成-2.8个百分点方向性下降（$p_{\mathrm{Global}}=0.129$未过显著性阈值），故本文将其严谨定位于辅助风险项而非独立核心贡献。

图4(b)检验命题1的有界效用必要性：在全部10个冻结权重上，$w_{\mathrm{vq}}\in[1.453,1.879]$，压力下$Q_{\mathrm{dom}}(\text{U}_0)$由标称5.537压缩至0.512（**10.82倍**）。虽然在常规幅值$k=1\times$下无界线性缩放略高0.9个百分点异步交付，但当分布外异步对数几率放大至$k=8\times$时，无界线性缩放的同状态虚拟队列支配率由100%骤降至**40.8%**，20% BLER达标率跌至55.6%（$r=5$）/ 35.6%（$r=3$）；而有界$V(t)\tanh(\cdot)$始终维持**100.0%**同状态支配率与**73.8% / 59.4%**达标率（领先**+18.1 / +23.8个百分点**，均$p_{\mathrm{Global}}<7\times 10^{-3}$）。此外，对`OARC-DynV`核心超参$\gamma_v\in[1,8]$与$v_{\min}\in[0.15,1.20]$拉宽8倍敏感性扫描表明，全部7组配置均保持**100.0%**分布内达标、**73.47%–73.48%**异步交付与**82.5%–86.9%**三冲击表现，具备平坦鲁棒工作区。

![图4：统一单切片7路留一消融与命题1分布外异步对数几率飙升支配不变性验证](figures_cn/fig4_loo_ablation_and_prop2_surge.svg)

### 4.5 零重训域外拓扑泛化、跨规模迁移与实时性评估

将16终端学得的冻结权重零重训直接部署至3类域外拓扑（$N=64$）与20/24/32终端扩展小区（$N=32$），并在隔离防热降频单核环境下评测逐批推理时延（GC暂停5轮中位P99），结果汇总于表3与图5。

在全部3类域外拓扑上，本文安全默认档（$r=5$）均实现全面领先：PLC高密混合下达**100% / 69.41%**（显著超越无因果归因CPPO **+5.90个百分点**，64/0/0，$<7\times 10^{-3}$，且反超CEM-ES的66.87%）；非对齐双跳TSN下达**100% / 62.89%**（领先3GPP CG **+18.70个百分点**，64/0/0，$<7\times 10^{-3}$）；多小区ICI干扰下达**95.3% / 64.69%**。在跨规模迁移方面，24终端（30 MHz）与32终端（40 MHz）下默认档分别取得**100% / 91.84% / 83.4%**与**100% / 94.52% / 82.8%**，双轴追平或超越全部对照；但在20 MHz高拥挤20终端小区上，本文策略以更高的异步交付（62.82%对比无因果归因CPPO的58.49%及CG的36.23%）换取了OLLA冲击下略低的保护余量（69.4%对比无因果归因版本的86.2%，两冲击均值71.6%对79.1%），且在32终端效率档（$r=3$）高BLER下虽较无因果归因版本提升**+13.75个百分点**（49.4%对35.6%，$p_{\mathrm{Global}}=0.0135$），但仍不及保守`CEM-ES r=3`（60.0%），表明跨规模零重训场景下以$r=5$为稳健首选。

在线计算开销方面（图5(b)），逐比特等价快速推理核在12组跨规模与跨冲击测试中与原实现保持**100.000%逐批决策哈希一致**，纯Python单核下$r=5$与$r=3$在16终端的P99时延分别为**186.0 $\mu$s / 180.7 $\mu$s**（占500 $\mu$s PDCCH时隙37.2% / 36.1%），在32终端的P99时延分别为**267.9 $\mu$s / 265.7 $\mu$s**（占53.6% / 53.1%），较未优化Python实现提速**2.10$\times$–2.43$\times$**，较同前端精确分支定界求解器（1,308.8 $\mu$s，严重超时）提速**4.93$\times$**，且已接近3GPP静态规则`CG Type-1`（230.0 $\mu$s）。

**表3 零重训域外拓扑（$N=64$）、跨规模迁移（$N=32$）与纯Python单核实时性综合对比**

| 调度方法 | PLC高密 (达标/异步) | 非对齐双跳TSN (达标/异步) | 多小区ICI (达标/异步) | 20 UE (异步 / 两冲击) | 24 UE (异步 / 两冲击) | 32 UE (异步 / 两冲击) | 16-UE P99 ($\mu$s) | **32-UE P99 ($\mu$s)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **本文 $r=5$（加速核）** | **100% / 69.41%** | **100% / 62.89%** | **95.3% / 64.69%** | **62.82%** / 71.6% | **91.84% / 83.4%** | **94.52% / 82.8%** | **186.0** | **267.9** |
| **本文 $r=3$（加速核）** | 100% / 76.60% | 98.4% / 64.07% | 93.4% / 67.74% | 66.33% / 68.1% | 93.30% / 78.1% | 95.14% / 73.1% | **180.7** | **265.7** |
| 无因果归因CPPO $r=5$ | 100% / 63.51% | 100% / 59.09% | 95.3% / 61.39% | 58.49% / **79.1%** | 86.96% / 83.1% | 91.77% / 82.8% | 198.8 | 355.3 |
| 零阶CEM-ES $r=5$ | 100% / 66.87% | 100% / 56.69% | 92.5% / 60.40% | 56.88% / 70.3% | 91.74% / 82.8% | 94.53% / 82.8% | 205.1 | 312.2 |
| 同前端精确B&B | — | — | — | — | — | — | 348.9 | 1,308.8 |
| 3GPP CG Type-1 + PF | 82.8% / 58.32% | 100% / 44.19% | 85.9% / 48.12% | 36.23% / 71.9% | 84.16% / 82.8% | 91.28% / 82.8% | 119.6 | 230.0 |

![图5：零重训域外拓扑与跨规模异步交付泛化及16/32终端单核实时性对比](figures_cn/fig5_extval_scale_and_latency.svg)

---

## 5 讨论与结语

从实用化视角审视，本文方法在运行包络与建模粒度上仍存在若干需要如实界定的适用边界。首先，尽管本文引入了1批CQI滞后、HARQ重传、双跳非对齐TAS门控与边缘多小区外生干扰抽象，但整体仍属MAC调度层离散时间仿真，尚未接入连续SINR链路级LDPC软合并译码、真实工业工厂抓包业务轨迹或软件定义无线电硬件测试床。其次，安全与效率权衡在极端拥挤与尾部场景依然客观存在：效率档$r=3$保留0.68%单帧运动控制尾部失守，20终端高拥挤OLLA冲击下本文策略为换取更高异步效率付出了局部保护余量代价；此外，全局28检验Holm校正下，本文相对3GPP CG与离线双评判家策略的三冲击优势、`VQ×DynV`交互项及`EMRI`独立增益均为正向但未过0.05阈值。再次，尽管所有学习基线严格共享960回合样本预算，但基于双评判家梯度的CPG-CPPO纯Python单种子训练时长（965 s）仍约为零阶CEM-ES（263 s）的3.7倍；同时命题1–4聚焦于有限时域支配界、守恒性与非抢占概率界，尚未建立无限时域遍历遗憾或策略梯度全局收敛速率理论。

综上，本文针对面向6G-TSN工业混合上行调度中“延迟反馈信用污染诱发规则滤网依赖”与“固定权衡难以兼顾标称零税与非平稳抗冲击”两类核心矛盾，提出了因果父授权信用归因约束策略优化（CPG-CPPO）与解耦双通道在线风控（OARC-DynV及Lex-BBF）协同框架。独立盲测与逐批反事实审计表明，精准的因果信用归因可将跨批误归因率降至0.0%、将安全默认档的滤网改写率由82.30%降至39.03%，使仅225参数的轻量虚拟队列网络在零失守下同时实现高效异步交付、强非平稳抗冲击与16/32终端全规模亚270 $\mu$s实时运行。后续工作将在独立高保真平台中进一步拓展至链路级物理层软合并、真实工业现场业务轨迹验证、多小区动态PRB协同干扰管理与遍历稳定性理论分析。

---

## 参考文献

[1] 3GPP TS 23.501. System architecture for the 5G System (5GS) [S]. V18/V19, 3rd Generation Partnership Project, 2024.
[2] IEEE Std 802.1Qbv-2015. IEEE Standard for Local and Metropolitan Area Networks—Bridges and Bridged Networks—Amendment 25: Enhancements for Scheduled Traffic [S]. IEEE, 2016.
[3] 3GPP TS 38.214. NR; Physical layer procedures for data [S]. V18/V19, 3rd Generation Partnership Project, 2024.
[4] NEELY M J. Stochastic Network Optimization with Application to Communication and Queueing Systems [M]. San Rafael, CA, USA: Morgan & Claypool, 2010.
[5] ANDREWS M, KUMARAN K, RAMANAN K, et al. Providing quality of service over a shared wireless link [J]. IEEE Communications Magazine, 2001, 39(2): 150–154.
[6] ZHAO J, WANG T, TONG H, et al. A joint flow scheduling scheme for the uplink of 5G-TSN in industrial Internet of Things systems [J]. IEEE Transactions on Cognitive Communications and Networking, 2026, 12.
[7] KIM H, KIM Y J, KIM W T. Deep reinforcement learning-based adaptive scheduling for wireless time-sensitive networking [J]. Sensors, 2024, 24(16): 5281.
[8] HE X, ZHUGE X, DANG F, et al. DeepScheduler: Enabling flow-aware scheduling in time-sensitive networking [C]//Proceedings of IEEE INFOCOM. New York, NY, USA: IEEE, 2023.
[9] BECKER L, DESHPANDE Y, KELLERER W. Joint resource allocation to transparently integrate 5G TDD uplink with time-aware TSN [J]. arXiv preprint arXiv:2511.23373, 2025.
[10] SCHULMAN J, WOLSKI F, DHARIWAL P, et al. Proximal policy optimization algorithms [J]. arXiv preprint arXiv:1707.06347, 2017.
[11] TESSLER C, MANKOWITZ D J, MANNOR S. Reward constrained policy optimization [C]//Proceedings of the International Conference on Learning Representations (ICLR). New Orleans, LA, USA, 2019.
[12] 3GPP TS 22.104. Service requirements for cyber-physical control applications in vertical domains [S]. V19.2.0, 3rd Generation Partnership Project, 2024.
[13] STOOKE A, ACHIAM J, ABBEEL P. Responsive safety in reinforcement learning by PID Lagrangian methods [C]//Proceedings of the 37th International Conference on Machine Learning (ICML). PMLR, 2020: 9133–9143.
[14] FREEDMAN D A. On tail probabilities for martingales [J]. The Annals of Probability, 1975, 3(1): 100–118.
[15] 3GPP TR 38.901. Study on channel model for frequencies from 0.5 to 100 GHz [S]. V18, 3rd Generation Partnership Project, 2024.
[16] RUBINSTEIN R Y. The cross-entropy method for combinatorial and continuous optimization [J]. Methodology and Computing in Applied Probability, 1999, 1(2): 127–190.
