# 候选Z E0业务场景审计：大型流程工业告警UE与聚合事件到达

日期：2026-10-21  
初始判定：**`CONDITIONAL_PASS_E0_LARGE_INDUSTRIAL_ALARM_UE__BLOCK_AGGREGATE_ARRIVAL_CALIBRATION`**  
当前判定：**`STOP_Z_NO_SOURCED_MASS_CONCURRENT_ACCESS_TIMESCALE`**  
权限：本文件只登记业务场景、R20/6GR机制映射、来源边界和下一价值门；不修改M0规范基座，不重开T/U/V，不授权业务仿真、参数扫描或RL训练。

## 1. 本轮要回答的问题

当前M0是否因为“遵循R20”而必须保持少量UE、显式configured-grant服务和无竞争？如果不是，能否在不改变固定题目及其“6G-TSN、混合流、VQ引导RL”三部分的前提下，建立一个有真实业务依据的“大规模事件UE＋聚合到达＋竞争接入”后继场景？

结论是：**可以建立R20/6GR对齐的后继场景，但当前只能条件通过业务E0。** M0实现的是迁移框架中为闭合事件和资源账本而选择的configured-grant子集；`MIGRATION_R16_TO_R20.md`已明确RAN2同时研究dynamic grant、configured grant和竞争上行，并要求竞争机制另列研究假设。RAN2工作稿进一步明确研究由多个UE共享的CB-PUSCH、碰撞、失败后重新尝试、成功BSR时延、碰撞率和UL PRB利用率。因此引入竞争接入不违背R20研究方向；但工作稿仍处于研究/FFS阶段，不能称为最终6G协议的完整实现。

## 2. 选定的真实业务骨架

优先场景为：

> **大型流程工业、化工或炼化场站中的原生无线气体/状态/资产异常探测器。正常状态下进行低频状态或存活上报；泄漏、设备故障或工艺异常发生时，一批空间相关探测器立即产生告警，随后提高状态上报频率。周期控制与状态流、非周期告警流共享同一aNB上行预算，告警先经CB-BSR暴露需求，再进入CG/动态授权数据服务，成功报文继续通过TSN/CQF到达安全或控制应用。**

它不是把一个I/O网关后的传感器数量直接当成无线竞争者。只有具有独立无线接入身份的原生无线探测器才计为事件UE；多个有线/短距传感器汇聚到一个5G I/O网关时，只计一个无线UE。这个区分决定实际竞争人口，必须在任何数值化之前冻结。

## 3. 来源支持与不能推出的内容

|来源|可以支持|不能据此推出|
|---|---|---|
|3GPP TS 22.104 Rel-19，§4.3、§5.3、A.2.3.2、A.2.3.3|工业通信同时包含周期确定性、事件触发的非周期确定性和混合流；事件包括过程越限、设备诊断、维护和告警。流程/资产监测存在大人口依据：流程监测密度可达1 UE/m²，资产管理示例可达100,000 UE；给出消息、期限和服务区域量级|没有给出一次事故影响多少探测器、告警相关性、同一CB机会活跃数或联合到达概率；人口上限不等于同时竞争数|
|5G-ACIA《5G for Automation in Industry》§4.5|制造业大规模无线传感器网络用于过程/设备监测和异常检测，并把mMTC的高连接密度作为发展方向|“每平方公里数百万设备”是能力愿景，不是特定工厂已经部署的实测人口|
|5G-ACIA《Assessment of 5G RedCap Devices for Industrial IoT》§6.2|原生无线工业传感器可以周期上报，也可以事件驱动推送告警；同时说明传感器经I/O网关汇聚时无线UE数不能按传感器数计算|没有给出事件到达分布、事故范围或CB-PUSCH资源需求|
|Gündoğan等，IEEE TNSM 2021，DOI 10.1109/TNSM.2021.3089549|以流程工业/炼化安全为具体对象：固定与随身气体探测器正常约每分钟上报状态，告警后至少每秒记录；安全消息要求约10 ms；完整状态小于1 kB；较大事故可能触发数百或数千探测器告警。作者声明业务需求有安全行业现场经验参与|论文网络实验主要使用50个受限节点，不能作为数百/数千5G UE的接入性能实测；“数百或数千”不是事故规模概率分布|
|3GPP R2-2606038，§6.2.1及附录CB-PUSCH研究结论|6GR研究dynamic/CG调度、多个UE共享CB-PUSCH、碰撞/重试、突发业务、碰撞率、成功BSR时延和UL资源效率|CB资源粒度、检测率、配置提前量和最终信令仍未冻结；不能直接恢复旧MCG-GF-NOMA的CTU/SIC/GB动作|
|3GPP TR 37.868 Rel-11 MTC Traffic Model 2|1,000至30,000 MTC设备在10 s内按Beta(3,4)激活，是标准化的高度同步接入压力模型|该报告明确把Traffic Model 2称为极端同步场景；它不是流程工业真实告警轨迹，也不是R20默认到达模型|
|UMH/ZeroSWARM Smart Manufacturing Dataset|提供现实工厂数字模型中的周期/非周期消息时间戳、状态变化和业务字段，可用于检查事件对象与数据管线|数据由工业仿真模型生成、规模有限，不足以校准大规模相关告警人口或6GR竞争接入|

本轮没有找到同时具备“真实大型工业部署、独立无线UE身份、告警产生时间、足够大人口、清晰许可”的公开trace。这个缺口不能用Joint Flow的10,000/50,000或TR 37.868的Beta分布冒充关闭。

## 4. 可继续使用的参数化业务合同

在获得到达校准前，只登记变量和来源范围，不选有利单点：

- `N_UE`：同一aNB服务区内的原生无线探测器人口；TS 22.104和5G-ACIA只提供人口/密度可能性，不自动确定实验值。
- `A_regular(t)`：正常状态的低频状态或存活上报。流程工业气体探测器案例给出约每分钟一次的业务量级。
- `C_incident`：一次事故实际影响并触发的探测器数。现有同行评议来源只支持“数百或数千”的场景范围，不给概率分布。
- `T_spread`：这些探测器从事故发生到产生首份告警的扩散时间；当前未知，是决定同一CB机会竞争强度的核心坐标。
- `A_alarm(t)`：进入告警状态后的持续状态上报；案例给出至少每秒一次的量级。
- `S_alarm`与`D_alarm`：告警消息大小和端到端期限；同行评议案例支持完整状态小于1 kB和安全类约10 ms，TS 22.104另给不同工业事件业务的消息/期限范围。两类来源不得混成单一“标准默认值”。

聚合首报可写为

\[
A_{\text{incident}}(k)=\sum_{i=1}^{C_{\text{incident}}}
\mathbf{1}\{\tau_i\in[k\Delta,(k+1)\Delta)\},
\]

其中`\tau_i`的联合分布保持未知。TR 37.868的Beta(3,4)只能作为单独标注的极端同步压力剖面；主业务结论必须对`C_incident`、`T_spread`和相关性作相图或来源约束的敏感性分析。

## 5. R20/6G-TSN控制映射

后继模型暂称`M0-CB`，与旧M0的关系是“保留端到端合同、增加需求发现层”，不是覆盖或修补旧结果：

1. 周期控制/连接状态流继续使用CG或已登记的显式数据服务机会；
2. 新产生的告警在aNB侧最初不可见，事件UE等待已生效CB-BSR机会；
3. 多UE选择相同时间/频率/DMRS资源时按保守R20研究语义碰撞失败，失败后在下一合法机会重新尝试；
4. BSR成功后，告警数据才获得CG/动态授权的数据服务资格；
5. CB-BSR、周期CG、告警数据和恢复资源共同计入固定PRB-symbol账本；
6. 已完成无线重组的消息继续使用M0的ACK、严格CQF边界和完整报文及时完成终点；
7. 唯一VQ仍是逐业务类/逐流及时服务合同债务，不读取未报告UE真实缓冲，也不替代负载信念；
8. RL若继续，只能负责有配置提前量的跨周期资源份额控制；窗内已知报文排序继续由强规则完成。

这保留固定题目的三部分：R20/6GR对齐无线接入与TSN/CQF端到端合同、周期状态/控制与非周期告警混合流、VQ引导的慢时标RL资源配置。

## 6. 初始E0判定（已由第10节更新）

|检查|判定|
|---|---|
|真实工业业务对象|通过：流程工业气体/异常探测、周期状态与事件告警均有独立来源|
|大规模人口可能性|条件通过：标准和产业材料支持高密度/大人口；具体aNB内独立无线UE数未冻结|
|相关事件突发|条件通过：同行评议来源明确提出较大事故下数百或数千探测器告警；联合到达分布未给出|
|R20竞争接入机制|通过：CB-PUSCH共享、碰撞、重试和评价量有工作稿依据|
|TSN与混合流映射|结构上通过：周期控制/状态与非周期安全告警可进入共同端到端合同；不得承诺有限资源下任意事故规模全部硬实时成功|
|动作物理杠杆|结构上通过：CB资源份额改变空闲、碰撞、发现时延和后续数据服务，而非只在已知报文间排序|
|真实数值可执行性|阻断：`N_UE/C_incident/T_spread`联合校准、CB成本/检测/响应/生效参数仍未闭合|
|RL增量|未知：若已知平稳到达＋解析占用分配或短belief MPC覆盖，则不进入RL|

综合判定为`CONDITIONAL_PASS_E0_LARGE_INDUSTRIAL_ALARM_UE__BLOCK_AGGREGATE_ARRIVAL_CALIBRATION`。它比候选V的两个事件UE更符合竞争机制，但不是通过扩大人口追正号：业务对象、人口范围和告警突发均来自新来源，旧V结果保持原范围停止。

## 7. 初始允许的下一步（已执行完毕）

### Z-E1S：聚合到达与无线人口闭合，仍不训练

优先级如下：

1. 寻找可合法取得的流程工业告警trace或作者公开artifact，至少包含探测器身份、告警时间、正常/事故状态和自然事件分组；
2. 若无trace，核查安全标准、行业案例或部署报告能否约束`C_incident`与`T_spread`，只形成区间或包络；
3. 同时闭合R20 CB-BSR的`c_cb`、`L_cfg`、`L_rsp`、选择数/DMRS和`p_det`参数化范围；
4. 只有上述至少形成非任意区间，才设计无训练的占用—完整报文—CQF相图，比较优化静态、负载估计＋解析分配和状态oracle；
5. 状态oracle在来源范围内没有逐流受保护完整消息增量，或增量只在极端压力剖面出现，则停止；存在增量后再比较Bayes/EWMA估计、VQ-DPP/MaxWeight和短belief MPC。

当前不允许选取一个Beta/Poisson单点、扩大资源扫描、实现学习器或用精确求解耗时替代RL价值证据。

## 8. Z-E1S公开证据第一轮检索结果

本轮继续核查了论文公开artifact和可公开取得的工业告警数据，结果没有关闭聚合到达缺口：

1. Gündoğan等论文的公开仓库包含复现实验所需代码、应用和说明，但顶层未提供流程工业事故告警到达trace，也没有可直接用于本项目的同站点多探测器事件数据发布。因此论文中的“数百或数千探测器可能告警”仍只能约束业务规模包络，不能生成联合到达分布。
2. UMH/ZeroSWARM Smart Manufacturing Dataset具有周期/非周期消息时间戳和工厂状态，许可清楚，但数据来自虚拟钢板冲压工厂的仿真，人口和事件机制也不对应大型流程工业事故。它可用于检查数据管线，不能认证大规模事件UE的真实聚合到达。
3. University of Padua公开的工业包装设备告警日志是真实数据，覆盖20台设备、154类告警，并含告警发生时间和设备标识，许可为CC BY 4.0；但这些设备位于全球不同工厂，不能把跨设备同时间告警合并成同一aNB下的共同事故，也不能把一台设备的多个告警码解释为多个独立无线UE。该数据最多作为单设备告警簇形态的辅助证据，不能校准`N_UE`、`C_incident`或同一竞争机会内的到达数。

因此Z-E1S第一轮结论为：**真实业务骨架已获得多源支持，但“同一站点、独立无线探测器、自然事故分组、足够细时间戳”的聚合到达证据仍未找到。** 候选Z继续保持条件通过，不进入业务仿真、参数选点或RL训练。下一次检索必须优先针对同一流程场站的多探测器事故日志、消防/气体检测事件报告或可联系作者取得的去标识数据；若仍无此类数据，只能建立来源约束的区间/包络研究，不能宣称trace驱动或真实分布校准。

## 9. Z-E1S第二轮：真实部署规模与事件时间尺度核查

第二轮没有继续泛搜“工业IoT数据集”，而是分别核查真实无线人口、设备原生上报时序和同站点告警传播。结果把候选Z进一步收窄：

1. **真实的大型无线人口成立。** Kalundborg炼厂在三个过程区域部署了122个GS01无线气体探测器，随后又增加17个，网络使用3个网关和18个接入点。Fadhili Gas Plant的ISA100网络接近3,000个设备，其中2,243个蒸汽疏水阀监测器、454个振动传感器和7个气体探测器。这证明大型流程场站可以有数百至数千个原生无线监测设备，但后一个数字不能被写成“数千个气体告警UE”。
2. **已公开设备时序不支持把全部人口压进毫秒级竞争。** GS01手册建议2 s发布周期；浓度足够高时探测响应约5 s，告警状态使用全部已配置时隙。其现网是已配对、网关管理的ISA100/PROFIsafe时隙网络，而不是设备在告警时临时争用同一个CB-PUSCH机会。它能支持“周期低频＋告警后提高上报”的业务形态，但不能直接认证毫秒级同步CB-BSR。
3. **真实共同异常会形成告警簇，但公开尺度偏慢且对象不同。** 同一工厂的真实案例记录80个告警变量在13 min内进入告警；Texaco炼厂事故前10.7 min出现275个告警；另一炼厂案例给出峰值400个告警/10 min。这些证据支持过程异常沿物理连接传播并形成告警洪泛，却是DCS告警变量/操作员告警，而不是独立无线UE的首包到达。按整个窗口计算的平均速率只能作数量级诊断，不能掩盖未知峰值，也不能换算成毫秒并发分布。
4. **同站点原始多传感器数据仍不足以补齐人口。** Mendeley公开煤矿数据来自同一真实地下矿井，包含28个传感器、1 s时间戳和8个甲烷计，许可为CC BY 4.0；但它是连续测量经调度系统汇总后的时序，不是无线包到达或CB竞争记录，甲烷计数量也不足以认证“大规模事件UE”。它可用于检验多点阈值越限是否存在时间相关性，不能用于校准上百UE的接入强度。

由此必须冻结一个新的区分：

> **大规模部署人口、同一事故中的相关告警、同一无线机会内的大规模竞争是三个不同事实。当前前两项有真实依据，第三项仍没有。**

候选Z原判定码保持不变，但`BLOCK_AGGREGATE_ARRIVAL_CALIBRATION`现在明确包含两个子缺口：`T_spread`/共同事件分组未知，以及现网预配置时隙到6GR CB-BSR需求发现的业务映射未认证。在这两个缺口关闭前，不得用122、139或近3,000的总人口直接设置同窗活跃UE数，也不得用安全消息的一般端到端期限替换具体探测器的秒级感知/发布时序。

这也改变下一步投入：经过两轮来源检索，继续泛搜数据集的边际价值已经很低。仅允许两类定向工作：一是寻找同一无线场站的告警首报/接入日志；二是核查是否存在另一类有权威依据、在100 ms或更短窗口内确有多UE共同事件首报的工业业务。若两类证据仍不存在，则候选Z应在E0停止，而不是以TR 37.868极端Beta压力模型代替真实主场景。

## 10. 最后一次定向闭合与E0停止决定

按第二轮预先写定的停止条件，最后核查了“100 ms及以下、多个设备由共同事件触发”的工业相邻业务。数字变电站的IEC 61850 GOOSE确实提供毫秒级事件通信和公开包级数据，但没有关闭候选Z的组合缺口：

- SmartGridComm公开数据是综合生成的18个IED、10 min场景；
- KIOS公开数据具有0.5 ms分辨率和GOOSE PCAP，但保护方案主要涉及IED1/IED2并由实时仿真器产生；
- 公开硬件在环数据使用少量真实IED，研究对象是GOOSE安全/故障通信，不是大量原生无线UE共享R20 CB-PUSCH；
- GOOSE本身通过已配置以太网多播和事件后重传实现快速可靠传播，不能仅因“事件＋毫秒时限”就改写成蜂窝竞争接入。

因此，三类证据仍然彼此分离：

1. 大型流程场站证明了数百至数千无线监测设备的人口；
2. 真实工厂证明了共同异常会形成告警洪泛，但公开时标主要为秒至分钟；
3. 数字变电站证明了毫秒级事件通信，但公开规模小且接入机制不是大规模蜂窝竞争。

没有来源同时支持“同一工业场站、大量独立无线UE、共同事件在100 ms及以下产生首报、适合R20 CB需求发现”。继续把三类不同系统拼成一个参数点将再次犯“用来源分别存在来冒充联合前提存在”的错误。故当前判定升级为：

> **`STOP_Z_NO_SOURCED_MASS_CONCURRENT_ACCESS_TIMESCALE`**

停止含义只覆盖候选Z及其“流程工业告警UE＋大规模短时CB竞争”主张，不否定大型无线监测、工业告警相关性、R20 CB-PUSCH机制或所有模型化同步压力研究。候选Z不进入相图、业务仿真、参数扫描、M0-CB实现或RL训练；TR 37.868 Traffic Model 2只能保留为标准化极端压力基线，不能充当真实主业务分布。

下一项B层工作不应继续寻找“更多设备”或“更短窗口”，而应先选择证据路线：若采用标准化模型研究，就明确把同步到达称为规范压力场景并限制外部有效性；若坚持真实业务主张，则控制问题必须接受真实规模/时标，而不能预设Joint Flow式碰撞强度。这个路线选择应在新候选E0完成，不能由候选Z自动授权实验。

## 11. 证据入口

- `r20_6g_tsn/MIGRATION_R16_TO_R20.md`；
- `docs/literature/standards/selected_20260929/R2-2606038.txt`；
- `r20_6g_tsn/docs/standards_adaptation_20261008/sources/ts_122104v190200p.pdf`；
- 5G-ACIA, *5G for Automation in Industry*, https://5g-acia.org/download/18740/ ；
- 5G-ACIA, *5G Traffic Model for Industrial Use Cases*, https://5g-acia.org/?jet_download=8e2604044c35dae7ae44aff76786c932cbe57807 ；
- 5G-ACIA, *Assessment of 5G Reduced Capability (RedCap) Devices for Industrial IoT*, https://5g-acia.org/download/24619/ ；
- C. Gündoğan et al., “The Impact of Networking Protocols on Massive M2M Communication in the Industrial IoT,” IEEE TNSM, 2021, DOI: https://doi.org/10.1109/TNSM.2021.3089549 ，作者公开稿：https://www.inet.haw-hamburg.de/papers/gklpf-inpmm-21.pdf ；
- 3GPP TR 37.868 V11.0.0, *Study on RAN Improvements for Machine-Type Communications*；
- Gündoğan等论文公开artifact, https://github.com/5G-I3/Impact-Industrial-IoT-2020 ；
- UMH/ZeroSWARM Smart Manufacturing Dataset, https://github.com/uwicore/Smart-Manufacturing-Dataset ；
- University of Padua, *Industrial packaging machine alarm logs*, https://researchdata.cab.unipd.it/1031/ 。
- ISA100 Wireless Compliance Institute, *Aramco Case Study: Deploying Large-Scale ISA100 Wireless Monitoring Systems*, https://isa100wci.org/learning-center/webinars/aramco-case-study-deploying-large-scale-isa100-wireless-monitoring-systems ；
- GasSecure/Equinor, *Kalundborg Refinery Wireless Gas Detection Case Study*, https://www.gassecure.com/storage/assets/Documents/statoil-kalundborg-refinery-cs-9105813-en-1806-2-V2.pdf ；
- Dräger, *GasSecure GS01 Hardware Manual*, https://www.draeger.com/Content/Documents/Products/gassecure-ifu-9301101-en.pdf ；
- J. Wang et al., “An Overview of Industrial Alarm Systems,” IEEE TASE, 2016, https://www.ece.ualberta.ca/~tchen/papers/WangJD_YangF_TASE_2016April.pdf ；
- M. Kozielski, M. Sikora and Ł. Wróbel, *Data on methane concentration collected by underground coal mine sensors*, https://doi.org/10.1016/j.dib.2021.107388 ，数据：https://data.mendeley.com/datasets/yd7vw4c5mk/1 。
- P. Biswas et al., *A Synthesized Dataset for Cybersecurity Study of IEC 61850 based Substation*, https://github.com/smartgridadsc/IEC61850SecurityDataset ；
- KIOS CoE, *Coordinated Overcurrent Protection Scheme IEC 61850 GOOSE Dataset*, https://zenodo.org/records/12960228 。

