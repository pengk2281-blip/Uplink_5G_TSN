# 6G-TSN 混合流调度文献集

这里集中保存或索引与本项目有关的论文和标准资料，方便查找研究场景、无线接入、端到端时序和调度方法的依据。22 篇选集复核于 2026-11-11，工业上行场景的来源比较更新于 2026-11-13。

这是一份面向当前项目的精选文献集，并非穷尽式系统综述。优先收录与工业混合业务、无线资源分配和 TSN 时序直接相关的同行评议论文；少量会议论文因机制特别贴近项目而保留。期刊声誉只是筛选因素之一，不代表文中的假设、方法或结果可以直接迁用。

## 怎么使用

- **先把场景和链路看清楚**：[R01](#r01) 了解复现起点；[R18](#r18)、[R19](#r19) 了解 5G 与 TSN 如何连接，以及工业无线 TSN 的常见问题。
- **看周期业务与突发业务如何使用无线资源**：[R03](#r03)、[R04](#r04)；R03 特别值得看初始授权、缓存报告与桥接时延的关系。
- **看已有学习方法与可能的对照**：[R06](#r06)–[R12](#r12)，比较研究对象、可观察信息、控制动作、基线和评价指标，避免只因都使用强化学习而认为方法等价。
- **看无线和下游队列的衔接**：[R09](#r09)、[R13](#r13)–[R15](#r15)；理解实际链路影响可补看 [R17](#r17)。
- **看 6G 方向和标准边界**：[R06](#r06)、[R16](#r16)、[R21](#r21)、[R22](#r22) 和下方[标准资料](#标准资料)。

**访问与核查状态**：每条分别标明本地或公开全文入口、或仅题录与摘要。可获取全文不等于本次已经逐式精读；论文摘要介绍的是作者自己的模型及结论。引用具体数字、协议条款、基线和实现细节前，请回到全文或标准版本核对。本地文件均保留原文件格式和版权提示，使用、分享以各文件的许可为准。

**2026-11-30 补充**：围绕 novelty/prior-art 审计新增 12 篇开放 PDF 与 4 份付费墙题录，并新增 `RL-Methods/` 第 5 类；逐项入口见 [`papers/_INDEX.md`](papers/_INDEX.md) 的“2026-11-30 新增”一节。本文下方的 22 篇阅读指南仍是原选集，不因新增文献而自动改变原编号和结论。

<a id="workcell-scenarios"></a>
## 工业上行场景的选取依据（2026-11-13）

**现行业务背景已固定为工业设备向控制端上报周期状态和事件。** [可复现的流表、无线授权时序、TSN 门表与可避免失期](workcell_periodic_event_resource_design.md#mixed-uplink-v1)。下文保留此前对具体工序及 K-J1 的选取意见；两车、增材制造的原始资料另见[候选文献与核算](industrial_uplink_vq_scenarios.md)。

**建议优先建模一个制造工作单元。** 现场设备周期性向可编程逻辑控制器（PLC）上报状态，另有传感器在工件到达指定位置时向 PLC 发送控制事件。事件晚到的业务含义是这次位置更新错过约定的控制时机。5G-ACIA 举过光电传感器向输送带 PLC 发送位置信息的例子。哪台传感器接哪个无线终端、每件工件是否触发多个传感器，以及从检测到控制动作还剩多久，都取决于单元布局。该工作单元是依据文献提出的研究模型。[5G-ACIA 工业流量模型，§3.3 表 1、§9.2](https://5g-acia.org/wp-content/uploads/2021/04/WP_5G_5G_Traffic_Model_for_Industrial_Use_Cases_22.10.19.pdf) · [组会纪要](../reports/无线端建模组会纪要与后续研究分析_20261111.docx)

| 要确定的量 | 可直接核对的依据 | 怎样用于本项目 |
|---|---|---|
| 周期业务的规模和终点 | NIST 修订版表 5、6 对闭环监督控制给出典型 10 条、最多 30 条无线链路，典型应用到应用时延要求 20 ms，严格要求 4 ms。Larrañaga-Zumeta 等 §6 在 5G-TSN 上行仿真中使用 10–30 条传感器到 PLC 的周期流，包长 40–250 B，周期 4–9 ms，PLC 端到端时延上限 4 ms。 | 可取论文范围下端的 **10 条周期流**作第一组文献参照。范围属于逐流配置，设备数另按接入映射清点。NIST 统计口径是链路，列的是用户需求。论文给的是包长，NIST 表中的净荷明确不含网络头。[NIST AMS 300-8 修订版](https://nvlpubs.nist.gov/nistpubs/ams/NIST.AMS.300-8r1-upd.pdf) · [R04 作者全文，§6](https://arvc.umh.es/documentos/articulos/COMCOM2024_5G_Configured_Grant_Scheduling_LarranagaLucasGozalvez.pdf) |
| 偶发控制事件和周期流如何共享上行 | Becker 等表 I–III、§V-B 的异构仿真共 48 条流，每个无线终端承载一条流。周期控制预分配资源，控制事件在剩余资源中动态获授，经过有线交换机。表 I 给控制事件 100–200 B、典型间隔 10–50 ms。图 5(b) 另用 50 ms 的包时延预算（PDB）评价超限。 | 这是最贴近基站自主授权的网络对照。48 是六个业务类别的总数。论文按业务类给先验突发量上界，让基站能在首授给足资源，值得保留为强规则。复用时需写明各类流的数量、到达规律和终点。原论文采用时间感知整形（TAS），项目的固定周期出口需要单列。[R03 作者全文](https://arxiv.org/pdf/2511.23373) · [5G-ACIA 工业 TSN 白皮书，表 1](https://5g-acia.org/wp-content/uploads/2021/04/5G-ACIA_IntegrationOf5GWithTime-SensitiveNetworkingForIndustrialCommunications.pdf) |
| 现有 20 B 短反馈来自哪里 | JointFlow 引用的 García-Morales 等表 5 给出闭环控制事件的净荷 20 B、时限 2 ms、平均 25 个节点、每节点平均间隔 30 s。设备阈值告警是另一行，分别为 32 B、5 ms、15 个节点、10 s。作者在单小区切片仿真中采用这些数值，确定性偶发业务使用共享免授权。 | 适合做保留旧短反馈语义的低负载参照。由两行均值合算约为每秒 2.33 条事件。JointFlow 另设一万和五万设备的集中接入仿真。K-J1 的四台周期设备和万台一次性分散到达应分别标为项目配置。把时限延伸到 TSN 出口、把免授权换为请求后授权，也都是项目选择。[García-Morales 等，表 5 与仿真方法](https://autoware-eu.org/documents/publications/Latency-Sensitive_5G_RAN_Slicing_for_I4.0_002.pdf) · [JointFlow 原文](https://doi.org/10.1109/TCCN.2025.3583193) · [K-J1 短窗输入](../../r20_6g_tsn/artifacts/kj1_short_feedback_window_v1_20261113/PROTOCOL.md) |

**现实校验。** Mogensen 等在丹麦工厂测得执行器标定单元的传感器汇聚器与 PLC 之间有 2 ms 周期，两个方向的包长中位数为 113 B 和 96 B。另一处视觉质检单元的图像处理单元向 PLC 上报，包间隔中位数 46 ms、包长中位数 204 B。它们是两个工作单元的以太网观测。作者明确说大部分应用的实际包时延预算未知。另有一套 AGV 与机器的实物试验台，PLC 管理四个 PROFINET I/O 设备，其中一个在车上，另三个在机器侧，双方经桥互联。四个 I/O 端点可以有具体业务含义，独立无线终端数仍由接线和网关决定。[工厂实测，图 1、3、4 与表 II](https://vbn.aau.dk/ws/portalfiles/portal/449182226/PID2021003433.pdf) · [AGV 与机器实物试验，§6.1、图 4](https://www.mdpi.com/1424-8220/23/1/158)

**另外两个有完整工序的参照。** Seliem 等的输送线质检仿真把来件检测、相机检查、机械臂分拣联系起来。表 I 有 6 条检测器到边缘单元的流和 3 条检查相机到边缘单元的流，帧时延上限分别为 100 μs 和 60 ms。检测器在工件经过期间每 500 μs 发送一次，工件之间休眠。设备数和突发由此有了工序解释。原网络是有线 TSN，旧出口单个周期就有 125 μs，任意到达相位下沿用检测流保证缺少依据。欧盟 DETERMINISTIC6G 的协同搬运则给出两台 AGV 的业务角色。D1.1 表 3.6 分开列出运动协调的 10 ms 周期和 10 ms 最大传输时延，服务注册则是偶发短突发。D4.5 §3.7 以传感值上行、控制命令下行的闭环仿真考察控制质量，使用实测桥接时延建模。公开时延数据可校验链路量级，逐笔授权效果需要显式的无线调度模型。[产线质检原文，§II、表 I](https://cora.ucc.ie/bitstreams/776ade4e-b292-4319-a1c0-a516f117890a/download) · [DETERMINISTIC6G 业务与需求](https://deterministic6g.eu/images/deliverables/DETERMINISTIC6G-D1.1-v1.0.pdf) · [验证报告](https://deterministic6g.eu/images/deliverables/DETERMINISTIC6G-D4.5-v1.0.pdf) · [公开桥接时延数据](https://github.com/DETERMINISTIC6G/deterministic6g_data/tree/main/PD-Wireless-5G-2a)

**可以逐条读取的工厂数据。** UWiCORE 的汽车车门冲压虚拟产线保存了约 19 小时、103 个通信节点的逐消息记录，包括时间、发送者、接收者、大小和时延要求。项目已核对 12,757,920 条记录。按已审查的跨域映射，单批统计数据 6.3 MB 要在 500 ms 内送达，仅净荷就需 100.8 Mbit/s，超过旧 100 Mbit/s 出口。这份数据适合解释工序如何产生并发消息，直接接入旧模型会把出口容量不足算成调度失败。[发布方数据与生成说明](https://github.com/uwicore/Smart-Manufacturing-Dataset) · [全量核查](../../r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106/REPORT.md) · [跨域容量核算](../../r20_6g_tsn/docs/UWICORE_INDEPENDENT_SCENARIO_SCREEN_20261106.md)

**下一步的决策。** 上述工作单元可以固定为首选业务候选。第一份流表应标出发送者、接收者、无线终端、周期或触发条件、包长的协议层，以及事件最晚何时到达 PLC。若现场动作窗口未知，可先评价完整事件到达时延并逐类列出丢失和未完成量。若模型只结算到出口，结果应明确写为出口交付。基站在同一申请、已发授权与反馈历史下挑选服务对象、时刻和容量，有线出口按共同配置执行。周期流的按期表现作为保护，同时核对改选一笔授权后哪条消息获益、哪条失期和资源差额。K-J1 的四台周期源保留在原压力对照中；六毫秒开发结果里两个出口相位的在途规则都优于自主 VQ-PPO。是否投资新训练取决于文献负载下有没有可由合法授权改变的延迟或损失。[论文目标](../../THESIS_GOALS.md) · [已完成的短窗对照](../../r20_6g_tsn/artifacts/kj1_short_feedback_window_v1_20261113/REPORT.md)

## 按组会问题对照这 22 篇文献（2026-11-11）

老师问的“其他人主要关注什么”，可以沿一条消息来回答。工业控制端需要数据在约定时间到达，而无线发送会遇到等待、竞争和信道变化。有的研究改变无线传输，使帧尽量按计划抵达；有的接受无线时延的波动，在两个网络交界处调整放行时间；还有的研究维持时间表所依赖的时钟。这些工作都讨论确定性，但“到达时间更稳定”“最新状态足够新”“更多原始消息赶上期限”是不同的评价目标。

本节按本地 PDF 核对了 20 篇的研究对象和主要方法，并重点回看 R03、R06、R09、R16、R21、R22 的机制或实验段落。R07 依据作者单位的题录与摘要，R18 依据公开综述的摘要和架构论述，仅作背景。以下归纳限于本项目选集，不作整个领域的篇数排名。R22 两个版本按一项研究计算。

| 研究者具体想解决什么 | 代表工作如何处理 | 对本项目有用的部分 |
|---|---|---|
| 移动设备信道变化，怎样保证控制命令可靠、按时到达？ | [R06](#r06) 的方向是**下行**。控制器周期产生帧，经 TSN、基站送到移动设备。设备利用信道信息、上一时刻的功率和重传信息，提出功率需求和重传次数，基站分配功率。作者在仿真中按时延及可靠性要求评价成功帧。见图 3–4、式（23）–（26）。 | 可学其从业务方向和成功条件推导控制动作的做法。本项目的事件先出现在终端，基站收到请求才知道该服务谁。R06 的局部观测、控制权限和无线误差模型均有具体前提，不能直接移用其算法收益。 |
| 怎样使经过蜂窝网的包仍按可预测的节奏进入有线网？ | [R21](#r21) 在两个 TSN 域之间接入 Rel-17 蜂窝网，入口整形、出口暂存早到包并定时放行。实物平台上，启用门控后，所测时延集中到约 7.763–7.767 毫秒。式（4）从进入 A 域计到离开 C 域。[R17](#r17) 以实际 5G 下行时延的高分位数选择有线开门窗口的偏移。 | 借鉴同一包在两侧的计时方法，同时看延迟和波动。早到包可以通过多等一会儿换取稳定；短期限事件可能付不起这段等待。这里的毫秒数、下行测量和可调整的门控均不直接用于 K-J1。 |
| 时间表靠什么维持？时钟或链路故障以后会怎样？ | [R16](#r16) 把对钟报文与工业数据放进对齐的周期窗口，在仿真中比较同步精度、数据时延和带宽使用。[R22](#r22) 比较主时钟重新选举与预设热备，考察失步持续多久、时钟偏离多少；网络分割会影响备用时钟能否覆盖设备。 | 论文提醒我们，把信令当作免费资源会高估可用发送机会。项目可以沿用相同的无线预算，计入请求、报告和固定维护的开销。当前共同理想时钟足以分析授权时序；同步恢复是另一个研究对象。 |
| 周期数据和临时需求共用上行时，基站怎样安排第一笔资源？ | [R03](#r03) 将周期流预留与按需分配结合。设备先请求资源，初次分配不足时可携带部分数据和缓存报告。作者还讨论了对大小分布较窄的业务，利用流配置中的最大突发数据量调整首次授权，减少后续等待。见 III-C/D、IV 和表 II。[R04](#r04)、[R05](#r05) 则处理不同周期的配置授权发生冲突。 | 这是与当前问题最接近的 5G 工作。要分别写明基站知道某类业务的典型长度、知道哪台设备有需求、知道设备此刻有多少待发数据这三件事。已知每条事件为 20 字节时，“收到请求后直接给足”应当作为有力对照。具体的 5/32 字节配置仍属于本项目。 |
| 无线发送时刻怎样改变下游队列与其他流的结果？ | [R09](#r09) 的 DecAge 由设备决定何时采样、选择哪个预配置发送时刻，以错开进入下游 CQF 的时间，关注信息新鲜度与能耗。[R15](#r15) 在有线侧规划流注入时刻。[R13](#r13) 还允许流量在有线与无线路径间拆分。[R01](#r01) 在网关根据无线已耗时间和预计有线时延筛选到达流。 | 可从出口期限往前推，检查一次发送能否赶上下游服务周期，并核对让出资源的消息。项目中的原事件已产生，基站不能推迟其产生或给它换路。当前下游是固定周期的有限先进先出队列，多跳 CQF 或可调门控带来的收益须另有依据。 |
| 当业务规模、路径或服务要求变化时，怎样分配有限资源？ | [R07](#r07) 用学习辅助粒子群搜索时触发流计划；[R08](#r08) 同时选发送偏移、队列偏移和资源块；[R10](#r10) 用全局控制面抽象多域资源；[R11](#r11) 在门控计划上在线调整时隙路径；[R12](#r12) 将服务质量映射与时触发流注入相结合。[R14](#r14) 的面向 6G 工业联邦学习同时考虑模型更新和突发业务，评价中包含学习精度。 | “用了强化学习”无法说明两种方法在解同一个问题。比较时先对齐决策者能看的信息、能改变的资源及最终评价。计算一份门控表、选择是否采样和基站当场给设备授权，各有不同的可行动作和决策成本。 |

另有两组文献适合说明前提。[R02](#r02) 与 [R20](#r20) 解释预配置竞争机会、重复发送和免授权接入为何适用于突发业务。在这条路径下，设备有数据后可以先发，时序与按请求分配首笔资源不同。[R18](#r18)、[R19](#r19) 可用来画清终端、基站、核心网、TSN 转译功能与控制器的关系，以及时间同步和服务质量配置分别位于哪里；具体的设备行为和数值应回到原始研究。

**对选题的判断。** 这些论文已经讨论了跨域调度、缓存报告、直接给足首次授权，以及无线发送挤占下游周期等机制。值得检验的是这些机制在同一个实际决策时刻怎样相互作用：多个终端已报告需求，基站只掌握此前收到的请求和反馈，哪一笔仍可执行的授权能让更多完整事件赶上出口期限？面向 6G 的联系在于工业无线与有线协同提供可预测交付；这 22 篇不足以证明该问题为 6G 独有，或文献中无人研究。

**目前最值得借鉴的三件事。** 第一，像 R03 那样写清哪些业务信息事先配置、哪些必须等终端上报，再解释多等一份报告换来了什么。第二，像 R09、R17、R21 那样沿同一条消息记录无线接收与有线出口，同时列出原本能按期、改选后却超时的其他消息。第三，像 R06 那样先明确成功条件，再选算法。现有 73 次配对改选中，12 次使被选设备从未按期变为按期，但其中全场只有 1 次净增，6 次持平、5 次净减；比较双方都给宽授权。这支持研究“已知需求之间怎样选”，更早报告或先给小授权的收益仍待举证。场景上最需要补的是来自同一业务的证据：哪些设备会因同一事件争用同一上行资源，消息的期限从哪里算起，以及迟到对接收方有什么后果。[项目模型约定](../../r20_6g_tsn/artifacts/kj1_wireless_comprehensive_audit_v1_20261103/scientific_model_contract.json) · [组会纪要与逐项记录，第 9–12 页](../reports/无线端建模组会纪要与后续研究分析_20261111.docx)

## 复核结果与阅读优先级

文献集中的 **22 篇论文**已用 DOI 与学术数据库、出版社或会议记录核对标题和发表来源；目前没有发现虚构或完全无关的条目。部分数据库使用在线发表年份，而本索引通常使用正式卷期年份，例如 R01 的在线发表为 2025 年、卷期为 2026 年。题录核对不能代替全文质量审查，也不能单凭题目或摘要判定研究空白。

考虑当前课题聚焦工业混合业务、上行资源竞争和端到端时序，建议按用途区分：

| 用途 | 文献 | 为什么读、主要边界 |
|---|---|---|
| 优先阅读 | [R01](#r01)、[R03](#r03)、[R04](#r04)、[R06](#r06)、[R08](#r08)、[R09](#r09) | 分别用于原论文复现、上行授权与业务信息、配置授权、面向 6G 的融合调度，以及时频资源与 CQF 协调。R06、R08、R09 已取得全文，可进一步比较模型和实验条件。 |
| 相关方法与场景参考 | [R07](#r07)、[R11](#r11)、[R12](#r12)、[R13](#r13)、[R15](#r15)、[R17](#r17)、[R18](#r18)、[R19](#r19)、[R21](#r21) | 适合补充跨域建模、CQF、测量与架构认识。它们各有业务、方向或机制差异，例如 R15 主要研究有线 CQF，R17 测量的是下行与 TAS。 |
| 历史与扩展背景 | [R02](#r02)、[R05](#r05)、[R10](#r10)、[R14](#r14)、[R16](#r16)、[R20](#r20)、[R22](#r22) | 分别补充原团队或相关作者的会议工作、通用资源抽象、联邦学习、同步业务、原论文的免授权接入以及同步故障恢复。与当前上行事件调度的直接对应较弱，不作为当前模型有效性的直接证据。 |

其中 R02 与 R01、R05 与 R04 的作者和研究主题部分重合，保留是为了追踪发展脉络，不把它们算作完全独立的验证。文献的上述优先级是依据当前课题相关性，不是对期刊或论文整体质量的排名。

## 全文获取状态

22 篇中，**20 篇已有本地 PDF**。此前从下载文件夹补入 R06、R08、R09、R10、R11、R12、R13 和 R16，另加入相关论文 R21；已核对九个文件的首页题名、作者、DOI 和页数，并核对复制前后的文件内容一致。R22 已保存项目网站 9 页稿和 IEEE 6 页会议版，两份文件均已核对。

以下 2 篇暂未存入本地。对没有发现公开版本的论文，仍可能存在检索时没有找到的合法副本；如需获取，可通过学校图书馆的订阅、馆际互借，或由研究者本人联系作者。对已确认开放的论文，连接失败不代表论文收费。

| 编号 | 本次未获取原因 | 获取方式 |
|---|---|---|
| R07 | 未找到可直接下载的公开全文；目前核查到题录和摘要。 | [IEEE DOI](https://doi.org/10.1109/TNET.2023.3276363)；可使用学校 IEEE 订阅或联系作者。 |
| R18 | **开放获取**；高校仓库的本机连接出现证书错误，出版社 PDF 接口未成功。 | [高校开放版本](https://addi.ehu.es/bitstream/handle/10810/76498/Toward_the_Integration_and_Convergence_Between_5G_and_TSN_Technologies_and_Architectures_for_Industrial_Communications_A_Survey.pdf?isAllowed=y&sequence=1)或[出版社页面](https://doi.org/10.1109/COMST.2024.3422613)，可在正常网络环境下重试。 |

## 原论文与相关无线接入
<a id="r01"></a>
### R01 · JointFlow：项目复现的原论文

J. Zhao 等，*A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems*，IEEE Transactions on Cognitive Communications and Networking，12: 2339–2354，2026（2025 年在线发表）。[DOI](https://doi.org/10.1109/TCCN.2025.3583193) · [本地原文 PDF](../../archive/paper_versions/A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf) · [项目全文提取稿](original_paper.md)

- **内容与价值**：面向工业场景，研究无线侧多配置免授权接入与 TSN 侧流调度，并用多智能体 PPO 确定配置。是区分“复现了什么”和“当前研究修改了什么”的首要依据。
- **边界**：这是作者论文中的模型，不是当前项目全部无线机制的规范依据；论文中的仿真收益也不自动适用于当前模型。

<a id="r02"></a>
### R02 · 原团队的相关会议工作

J. Zhao 等，*Deterministic Flow Scheduling in 5G-TSN for IIoT: A Learning-Based Adaptive MCG-GF-NOMA Approach*，IEEE/CIC ICCC，2025。[DOI](https://doi.org/10.1109/ICCC65529.2025.11148637) · [本地 PDF](papers/Deterministic_Flow_Scheduling_in_5G-TSN_for_IIoT_A_Learning-Based_Adaptive_MCG-GF-NOMA_Approach.pdf)

- **内容与价值**：讨论自适应多配置免授权资源及学习调度，可与 R01 对照其问题、动作和基线。
- **边界**：会议论文与期刊论文存在作者和主题重合，具体差异以各自原文为准，不能当作完全独立的两项证据。

<a id="r03"></a>
### R03 · 上行资源与 TSN 时序联合安排

L. Becker、Y. Deshpande、W. Kellerer，*Joint Resource Allocation to Transparently Integrate 5G TDD Uplink with Time-Aware TSN*，IEEE/IFIP NOMS，2026。[DOI](https://doi.org/10.1109/NOMS69089.2026.11668258) · [本地作者预印本](papers/5G-TSN/2026_Becker_Joint_Resource_Allocation_Preprint.pdf) · [在线全文](https://arxiv.org/html/2511.23373)

- **内容与价值**：面向工业周期与不定期业务，研究 5G 上行与有线 TSN 的联合安排。第 III-C、III-D 和 IV-A 节说明：设备先请求资源，初始授权可同时承载部分数据和缓存报告；如果提前掌握相关业务大小信息，也可以安排足够大的初始授权。这对理解“先获知需求，再决定发送容量”及其时间代价很有帮助。
- **边界**：文章讨论的是 5G 和 TAS，结果来自其仿真配置；它支持机制层面的讨论，不规定本项目必须使用某个固定字节数或资源块数。

<a id="r04"></a>
### R04 · 配置授权与工业周期流

A. Larrañaga-Zumeta 等，*5G Configured Grant Scheduling for Seamless Integration with TSN Industrial Networks*，Computer Communications，226–227: 107930，2024。[DOI](https://doi.org/10.1016/j.comcom.2024.107930) · [本地公开版本 PDF](papers/5G-TSN/2024_Larranaga_5G_Configured_Grant.pdf) · [Zenodo 来源](https://zenodo.org/records/14203215)

- **内容与价值**：研究配置授权如何与 TSN 周期业务协调，可参考周期发送机会的配置、时间对齐与资源冲突处理。
- **边界**：论文主要围绕周期业务，不能直接用来证明本项目突发事件到达、消息大小或强化学习调度的具体假设。

<a id="r05"></a>
### R05 · 配置授权的相关会议工作

A. Larrañaga 等，*5G Configured Grant Scheduling for 5G-TSN Integration for the Support of Industry 4.0*，WONS，2023。[DOI](https://doi.org/10.23919/WONS57325.2023.10062219) · [本地 PDF](papers/5G-TSN/2023_Larranaga_CG_Industry4.pdf) · [会议文库](https://dl.ifip.org/db/conf/wons2023/wons2023/1570866083.pdf)

- **内容与价值**：介绍工业周期流的配置授权安排，可以和同方向的 R04 一起阅读。
- **边界**：这是会议论文，和 R04 有作者及研究主题重合；作者公开版本注明供个人使用、不得再分发。

## 学习调度与跨域相关工作

<a id="r06"></a>
### R06 · 6G 场景中的多智能体调度

Z. Sheng 等，*Toward Deterministic 6G HRLLC: A Multi-Agent DRL-Based Traffic Scheduling Method in HRLLC and TSN Converged Networks*，IEEE Transactions on Wireless Communications，25: 15054–15068，2026。[DOI](https://doi.org/10.1109/TWC.2026.3681400) · [本地 PDF](papers/6G-TSN/2026_Sheng_HRLLC_TSN_MAPPO.pdf) · [题录和摘要](https://www.researchgate.net/publication/403782109_Toward_Deterministic_6G_HRLLC_A_Multi-Agent_DRL-Based_Traffic_Scheduling_Method_in_HRLLC_and_TSN_Converged_Networks)

- **内容与价值**：摘要显示，文章考虑移动工业设备，分析融合网络的端到端时延与可靠性，并提出多智能体 PPO 调度。它在“面向 6G 的工业 TSN + 学习调度”上与本项目很近，可优先结合全文比较。
- **边界**：已取得全文并核对首页；具体业务方向、信息可见性、动作及实验公平性仍待进一步比较，不能据此断言本项目的创新差异或算法优势。

<a id="r07"></a>
### R07 · 强化学习辅助端到端调度搜索

X. Wang 等，*Reinforcement Learning-Based Particle Swarm Optimization for End-to-End Traffic Scheduling in TSN-5G Networks*，IEEE/ACM Transactions on Networking，31(6): 3254–3268，2023。[DOI](https://doi.org/10.1109/TNET.2023.3276363) · [高校题录与摘要](https://research.polyu.edu.hk/en/publications/reinforcement-learning-based-particle-swarm-optimization-for-end-/)

- **内容与价值**：将 5G 系统抽象为 TSN 逻辑桥，用 Double Q-learning 辅助分层粒子群搜索时触发流的端到端调度方案，可参考问题定义和传统优化结合学习的方法。
- **边界**：当前索引依据题录和摘要；其学习方法、时间触发流设置与本项目在线无线授权决策并不相同。

<a id="r08"></a>
### R08 · 时触发业务的时频资源调度

X. Zhang、Y. Lu，*Dynamic Resource Scheduling for Time-triggered Flows With Deep Reinforcement Learning Algorithm in TSN-5G Network*，IEEE Internet of Things Journal，13(16): 36073–36089，2026。[DOI](https://doi.org/10.1109/JIOT.2026.3696316) · [本地 PDF](papers/5G-TSN/2026_Zhang_Time_Triggered_PPO_TSN_5G.pdf) · [出版社页面](https://ieeexplore.ieee.org/abstract/document/11534637/)

- **内容与价值**：摘要提出基于 PPO 的时频资源调度，联合考虑发送时间偏移、队列偏移和资源块分配，面向信道波动下的时间触发业务，可用于比较状态、动作和约束的设计。
- **边界**：已取得全文并核对首页，不能将它的周期业务结论直接推广到突发事件业务。

<a id="r09"></a>
### R09 · DecAge：配置授权与 CQF 的协同

M. Li 等，*DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks*，IEEE Transactions on Network Science and Engineering，11(1): 543–555，2024。[DOI](https://doi.org/10.1109/TNSE.2023.3301879) · [本地 PDF](papers/5G-TSN/2024_Li_DecAge_5G_TSN.pdf) · [题录与摘要](https://eurekamag.com/research/099/822/099822700.php)

- **内容与价值**：研究配置授权的时间偏移、下游 CQF 和分布式流调度，关注信息新鲜度与队列溢出。对判断跨域时间安排和学习调度是否已有相近工作很重要。
- **边界**：已取得全文并核对首页；其设备侧决策、信息与现有项目调度器的差别，需要读全文后逐项比较。

<a id="r10"></a>
### R10 · 融合网络中的端到端资源抽象

Z. Cheng 等，*Intelligent End-to-End Deterministic Scheduling Across Converged Networks*，IEEE Transactions on Mobile Computing，24(4): 2504–2518，2025。[DOI](https://doi.org/10.1109/TMC.2025.3530486) · [本地 PDF](papers/5G-TSN/2025_Cheng_E2E_Deterministic_Scheduling.pdf)

- **内容与价值**：通过端到端资源抽象和深度强化学习研究融合网络调度，可参考如何将不同网络资源统一表示、描述时延与可靠性要求。
- **边界**：已取得全文；这是通用融合网络模型，是否包含本项目的无线请求、反馈和 CQF 行为，还需具体比较。

<a id="r11"></a>
### R11 · 异步跨域调度与学习方法

J. Zhang 等，*An Ensemble Deep Reinforcement Learning-Based Asynchronous Scheduling Mechanism for 5G-TSN*，IEEE Open Journal of the Communications Society，7: 1507–1522，2026。[DOI](https://doi.org/10.1109/OJCOMS.2026.3659198) · [本地 PDF](papers/5G-TSN/2026_Zhang_Ensemble_Asynchronous_5G_TSN.pdf) · [公开正文页面](https://www.researchgate.net/publication/400246762_An_Ensemble_Deep_Reinforcement_Learning-Based_Asynchronous_Scheduling_Mechanism_for_5G-TSN)

- **内容与价值**：组合多个强化学习方法生成门控安排，并设计在线异步流调度；可参考无线波动、跨域时间不匹配和基线设置。
- **边界**：该文主要控制门控与路径时隙，仿真结果不能视为对本项目无线授权动作或实际部署效果的验证。

<a id="r12"></a>
### R12 · QoS 映射与跨层调度

H. Li 等，*Cross-Layer Scheduling Optimization of 5G-TSN Integrated Networks Based on QoS Mapping and Joint Scheduling*，IEEE Open Journal of the Communications Society，7: 8714–8730，2026。[DOI](https://doi.org/10.1109/OJCOMS.2026.3716301) · [本地 PDF](papers/5G-TSN/2026_Li_Cross_Layer_QoS_5G_TSN.pdf) · [公开正文页面](https://www.researchgate.net/publication/410764007_Cross-Layer_Scheduling_Optimization_of_5G-TSN_Integrated_Networks_Based_on_QoS_Mapping_and_Joint_Scheduling)

- **内容与价值**：讨论 QoS 映射、5G 传输时延和时触发流注入时刻，可用于梳理无线与 TSN 接口处的时间假设。
- **边界**：主要针对文中的时触发流和跨层方案，不等于覆盖本项目所有事件流、上行授权和下游队列细节。

<a id="r13"></a>
### R13 · 跨有线与无线域的资源安排

H. Su 等，*A Hierarchical 5G-TSN Integrated Architecture With Load-Balancing Oriented Resource Allocation*，Journal of Network and Computer Applications，251: 104488，2026。[DOI](https://doi.org/10.1016/j.jnca.2026.104488) · [本地 PDF](papers/5G-TSN/2026_Su_Hierarchical_5G_TSN.pdf) · [出版社页面与摘要](https://www.sciencedirect.com/science/article/pii/S1084804526000639)

- **内容与价值**：研究分层融合架构、流量分配与无线资源安排，可用于比较 TSN 注入时刻、CQF 和资源协调的研究方式。
- **边界**：已取得全文并核对首页；作者考虑的分层拓扑与流分裂不能默认等同于本项目链路。

## CQF、6G 背景与测量

<a id="r14"></a>
### R14 · DetFed：CQF 与工业流量调度

D. Yang 等，*DetFed: Dynamic Resource Scheduling for Deterministic Federated Learning Over Time-Sensitive Networks*，IEEE Transactions on Mobile Computing，23(5): 5162–5178，2024。[DOI](https://doi.org/10.1109/TMC.2023.3303017) · [本地作者网站版本](papers/6G-TSN/2024_Yang_DetFed.pdf) · [原来源](https://qiang-john-ye.github.io/Papers/DetFed_Dynamic_Resource_Scheduling_for_Deterministic_Federated_Learning_Over_Time-Sensitive_Networks.pdf)

- **内容与价值**：面向工业联邦学习，将 CQF、周期资源和突发安全业务放在同一背景中讨论，使用 D3QN 做资源安排。第 IV 节中的双队列切换、周期及端到端约束适合理解 CQF 模型。
- **边界**：主要目标是联邦学习模型传输与训练，不是直接复现本项目无线调度；本地 PDF 载有原出版物许可提示，请按原许可使用。

<a id="r15"></a>
### R15 · CQF 的注入时刻规划

J. Yan 等，*Injection Time Planning: Making CQF Practical in Time-Sensitive Networking*，IEEE INFOCOM，2020。[DOI](https://doi.org/10.1109/INFOCOM41043.2020.9155434) · [本地作者团队版本 PDF](papers/5G-TSN/2020_Yan_Infocom_Injection_Time_Planning.pdf) · [作者团队公开仓库](https://github.com/fast-codesign/paper-base)

- **内容与价值**：研究数据流进入网络的时间如何影响 CQF 队列资源利用，是讨论跨周期等待和注入时间规划的重要已有工作。
- **边界**：这是有线 CQF 侧规划文献，不是 5G 上行授权研究；已取得作者团队公开 PDF 并核对首页和摘要，详细模型及结论仍需按原文核对。

<a id="r16"></a>
### R16 · 面向 6G-TSN 的时间同步与工业业务

P. Muñoz 等，*Joint Scheduling of IEEE 802.1AS gPTP and Industrial Data Traffic in TSN-6G Networks*，IEEE Access，13: 99842–99862，2025。[DOI](https://doi.org/10.1109/ACCESS.2025.3577021) · [本地 PDF](papers/6G-TSN/2025_Munoz_gPTP_TSN_6G.pdf) · [高校公开作者版本](https://digibug.ugr.es/bitstream/handle/10481/104513/Joint_Scheduling_of_IEEE_802.1AS_gPTP_and_Industrial_Data_Traffic_in_TSN-6G_Networks.pdf?isAllowed=y&sequence=1)

- **内容与价值**：研究同步报文与工业数据在 TSN-6G 设想网络中的联合安排，可参考时间同步及网络架构相关假设。
- **边界**：这是仿真研究，涉及 TAS 和同步流，不能表述为现成 6G 部署，也不能替代本项目 CQF 的具体实现依据。

<a id="r17"></a>
### R17 · 真实 5G 时延与 TSN 调度的关系

P. Rodríguez-Martín 等，*Impact of 5G Latency and Jitter on TAS Scheduling in a 5G-TSN Network: An Empirical Study*，IEEE Internet of Things Journal，13(12): 25671–25688，2026。[DOI](https://doi.org/10.1109/JIOT.2026.3673410) · [本地公开版本 PDF](papers/5G-TSN/2026_Rodriguez_5G_Latency_Jitter_Preprint.pdf) · [作者预印本页](https://arxiv.org/abs/2603.07309)

- **内容与价值**：用商用 5G 网络与 TSN 交换机测量，研究无线时延和抖动如何影响 TAS 时间窗口，可帮助说明真实无线链路的时延不确定性。
- **边界**：实验针对 **5G 下行 + TAS**，不能把其实测时延数值直接作为项目上行或 CQF 的结论。

<a id="r18"></a>
### R18 · 5G 与 TSN 架构综述

J. Sasiain 等，*Toward the Integration and Convergence Between 5G and TSN Technologies and Architectures for Industrial Communications: A Survey*，IEEE Communications Surveys & Tutorials，27(1): 259–321，2025。[DOI](https://doi.org/10.1109/COMST.2024.3422613) · [高校公开全文](https://addi.ehu.es/bitstream/handle/10810/76498/Toward_the_Integration_and_Convergence_Between_5G_and_TSN_Technologies_and_Architectures_for_Industrial_Communications_A_Survey.pdf?isAllowed=y&sequence=1)

- **内容与价值**：系统梳理 5G 与 TSN 互通架构、工业应用、标准和已有研究，适合建立基站、5G 系统、翻译功能及 TSN 控制器之间的整体图景。
- **边界**：综述聚焦 5G 与 TSN，发表时间决定它不能替代后续 Rel-20 研究进展；本次保留在线全文入口。

<a id="r19"></a>
### R19 · 无线 TSN 技术综述

K. Zanbouri 等，*A Comprehensive Survey of Wireless Time-Sensitive Networking (TSN): Architecture, Technologies, Applications, and Open Issues*，IEEE Communications Surveys & Tutorials，27(4): 2129–2155，2025。[DOI](https://doi.org/10.1109/COMST.2024.3486618) · [本地作者版本 PDF](papers/General-TSN/2025_Zanbouri_Wireless_TSN_Survey_Postprint.pdf) · [作者公开来源](https://narahim.github.io/assets/pdf/COMST-TSN.pdf)

- **内容与价值**：覆盖无线 TSN 架构、不同无线技术、应用和研究挑战，可帮助把 5G/6G 放在更广的无线 TSN 背景下理解。
- **边界**：综述涵盖的不止蜂窝网络；引用具体实现和性能时仍需追溯到它所引用的原始研究。

<a id="r20"></a>
### R20 · 多配置免授权接入的相关基础

Y. Liu 等，*Optimization of Grant-Free NOMA With Multiple Configured-Grants for mURLLC*，IEEE Journal on Selected Areas in Communications，40(4): 1222–1236，2022。[DOI](https://doi.org/10.1109/JSAC.2022.3143264) · [本地作者预印本 PDF](papers/5G-TSN/2022_Liu_Grant_Free_NOMA_MCG_Preprint.pdf) · [预印本来源](https://arxiv.org/abs/2111.09284) · [高校公开全文](https://www.eecs.qmul.ac.uk/~maged/Optimization%20of%20grant-free%20NOMA%20with%20multiple%20configured-grants%20for%20mURLLC.pdf)

- **内容与价值**：研究海量低时延接入下的多配置授权和资源配置，是理解 R01、R02 所采用无线接入思路的有价值背景。
- **边界**：其对象是免授权 NOMA，不直接提供当前项目动态授权、缓存报告或 TSN 联合建模的完整依据。

<a id="r21"></a>
### R21 · 面向 6G 的跨域门控与时延协调

H. Li 等，*Enabling End-to-End Determinism With Cross-Domain Traffic Scheduling Mechanism Towards 6G*，IEEE Networking Letters，7(4): 308–312，2025。[DOI](https://doi.org/10.1109/LNET.2025.3610703) · [本地 PDF](papers/6G-TSN/2025_Li_Cross_Domain_Determinism_Towards_6G.pdf)

- **内容与价值**：研究蜂窝网络与多个 TSN 网络之间的门控协调，利用蜂窝域时延范围安排两侧发送时间。文中使用 5G Release 17 与 TSN 交换机组成的实体测试环境，评估端到端时延变化；适合参考跨域架构和时间衔接。
- **边界**：文章面向未来 6G 场景，但测试使用的是 5G；主要研究周期流和跨域门控，不直接验证本项目的事件流无线授权或 CQF 模型。

<a id="r22"></a>
### R22 · 6G-TSN 时钟故障与同步恢复

M. Ahmed 等，*Analysis of Time Synchronization for 6G-TSN Networks with Hot Standby*，ICCCN，2025。[会议版 DOI](https://doi.org/10.1109/ICCCN65249.2025.11134023) · [本地 IEEE 6 页会议版](papers/6G-TSN/2025_Ahmed_6G_TSN_Time_Sync_Hot_Standby_IEEE_ICCCN.pdf) · [本地项目网站 9 页稿](papers/6G-TSN/2025_Ahmed_6G_TSN_Time_Sync_Hot_Standby.pdf) · [项目网站原文件](https://deterministic6g.eu/images/publications/Analysis_5G_TSN_Time_Sync.pdf) · [高校会议题录](https://research.jku.at/en/publications/analysis-of-time-synchronization-for-6g-tsn-networks-with-hot-sta/) · [两版逐项对照](r22_version_comparison.md)

- **内容与价值**：通过仿真分析主时钟或链路故障后，备用时钟接替对网络同步的影响；适合补充理解时间同步可靠性和故障恢复。
- **边界**：主要研究同步机制，而非上行授权或工业业务调度；文中使用的 6G 系统是研究性抽象，不能当作实际 6G 部署验证。
- **版本核查（2026-11-11）**：已逐项比较两版全文和图表：摘要、主要实验条件、故障场景及总体结论一致；9 页稿额外展示一张时钟伺服图。会议版图 5 与 9 页稿图 6 对应同一时钟漂移场景，但部分设备曲线不同，原因尚无法核实；其他对应结果图的趋势相近，未取得原始数据进行逐点核验。两版图号及参考文献编号不同，具体见[对照记录](r22_version_comparison.md)。
- **引用建议**：正式著录优先使用 ICCCN 会议版题录、DOI 和对应图号；引用仅在 9 页稿中出现的图示或该稿的具体曲线时，应明确注明所用稿件。两份文件属于同一研究，不作为两篇独立证据。会议版 PDF 带有机构授权标识，使用和分享应遵守原文件许可。

## 标准资料

标准与研究论文分开使用：技术规范（TS）用于核对适用版本的具体行为；技术报告（TR）用于了解需求或正在研究的方向，不能把尚待讨论的内容当作已定稿的设备实现。

| 资料 | 本项目可参考的问题 | 入口与边界 |
|---|---|---|
| 3GPP TR 22.870 V20.0.0，Release 20 | 面向 6G 的业务场景和需求，例如工业移动机器人场景。 | [项目内文本](standards/selected_20260929/22870-k00.txt)；场景参数需按对应条款核对，不能把某一条件无差别搬到本项目。 |
| 3GPP TR 38.760-2 V0.4.0，Release 20 研究草案 | 6G 无线接入网第 2 层相关研究，包括有关业务信息的研究思路。 | [项目内原始压缩包](../reports/3gpp_sources/38760-2-040.zip) · [3GPP 版本页](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=4474)。截至 2026-11-11，版本页列示 V0.4.0；仍是草案，不等于 6G 已定稿规范。 |
| 3GPP TS 38.321 V19.4.0 | NR 媒体接入控制层中调度请求、缓存状态报告、组包等具体规则。 | [ETSI 发布版本](https://www.etsi.org/deliver/etsi_ts/138300_138399/138321/19.04.00_60/ts_138321v190400p.pdf)；应按项目实际实现逐项比较，不凭引用规范就宣称完整一致。 |
| 3GPP TS 38.322 V19.2.0 | 无线链路控制层的分段与重组等机制。 | [ETSI 发布版本](https://www.etsi.org/deliver/etsi_ts/138300_138399/138322/19.02.00_60/ts_138322v190200p.pdf)；适用行为还取决于具体的工作模式与配置。 |
| 3GPP TS 38.214 V19.4.0 | 物理层数据传输过程与传输块大小计算。 | [ETSI 发布版本](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/19.04.00_60/ts_138214v190400p.pdf)；计算结果取决于符号、资源块、调制编码等配置，不规定项目固定使用某两档容量。 |
| IEEE 802.1Qch | CQF 周期队列与转发机制的标准方向。 | [IEEE 工作项介绍](https://1.ieee802.org/tsn/802-1qch/)；项目下游模型与完整 CQF 的差异需以当前代码和相应标准条款为准。 |

## 项目中已有的相关材料

- [原论文全文提取稿](original_paper.md)：便于检索原文，正式引用仍建议与原 PDF 对照。
- [已有文献差异地图](novelty_delta_literature_map.md)：保留早期相关工作梳理；其中对旧方案及新颖性的判断属于当时记录，须结合当前项目与原论文重新核对。
- [已有最近邻与获取情况](closest_work_obtainability.md)：历史检索入口；文中的旧工作假设和优先级不自动沿用到当前研究。
- [背景论断核对](background_claim_verification.md)、[GLOBECOM 相关工作分析](neighbor_analysis_globecom2024_fdrs.md)：按需查阅。
- 原始标准资料集中于 [standards/](standards/)，论文按主题集中于 [papers/6G-TSN/](papers/6G-TSN/)、[papers/5G-TSN/](papers/5G-TSN/)、[papers/Factory-PLC/](papers/Factory-PLC/)、[papers/General-TSN/](papers/General-TSN/)，分类索引见 [papers/_INDEX.md](papers/_INDEX.md)。用户下载文件中有文章标明机构许可，使用及对外分享应遵守相应来源的授权。

## 后续维护约定

1. 新增时先按 DOI 或完整标题查重；记录作者、标题、发表来源、年份、原始链接和可获取版本。
2. 写清研究对象、对项目有什么用、与项目哪些条件不同；未拿到全文时只做题录和摘要层面的记录。
3. 论文按主题保存在 `papers/6G-TSN/`、`papers/5G-TSN/`、`papers/Factory-PLC/`、`papers/General-TSN/`，并保留原版权信息。受限全文应遵守来源许可，不绕过访问限制。不要把预印本标成正式出版版本。
4. 新文献可能改变对研究空白、业务场景或方法价值的判断，但不能直接改判已冻结实验，也不构成重启实验的授权。
