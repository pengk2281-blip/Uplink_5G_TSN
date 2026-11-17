# 当前执行来源登记

更新日期：2026-10-01。执行检查的唯一来源表为[配置来源登记](../configs/source_registry.json)，记录仓库内全文/原件路径、版本、状态和SHA-256。原始本地DOCX/PDF路径与哈希分别保留在`assessment_20260930/local_inventory.json`与`paper_inventory.json`。

## 当前稳定source_id

| source_id | 资料及版本 | 使用范围 |
|---|---|---|
| STD_RAN1_050 | TR38.760-1 V0.5.0，clean全文，Draft | §5.2 NR结构起点；§5.6.2 PUSCH；§5.6.3 HARQ方向，非最终TS |
| STD_RAN2_020 | TR38.760-2 V0.2.0，R2-2606038，Draft | §6.2.1调度/报告和CG研究；不由此填入具体ACK时延 |
| STD_RAN3_070 | TR38.760-3 V0.7.0，R3-263610，Draft | 当前架构依据；替代旧V0.6.0，不推导转送时延为零 |
| STD_RAN4_001 | TR38.760-4 V0.0.1，Draft | RF早期研究，不是完整最终RF要求 |
| STD_SCENARIO_38914_20000 | TR38.914 V20.0.0 | §4.13 InF；§5.1.7无线时延；§5.1.10特定包长可靠性需求 |
| STD_REL16_21916_1620 | TR21.916 V16.2.0 | Rel-16阶段背景 |
| STD_SERVICE_22870_20000 | TR22.870 V20.0.0 | 6G业务/场景研究，不替代空口机制定义 |
| STD_NR_38211_1640 | TS38.211 V16.4.0，原PDF | 表4.2-1/4.3.2-1：30 kHz对应0.5 ms normal-CP slot，仅用于选定NR研究起点 |
| PAPER_JOINT_FLOW | A Joint Flow Scheduling Scheme…，DOI 10.1109/TCCN.2025.3583193 | §III的125 μs TSN研究周期、应用期限、AoS/CMA-PPO及原5G机制 |
| PAPER_FDRS | End-to-end Flow Scheduling Optimization…，本地全文 | 队列矩阵、QMIX/DRQN及网关流注入offset，不能描述成固定规则算法 |
| PAPER_DECAGE | DecAge: Decentralized Flow Scheduling…，本地全文 | 虚拟CQF推演与学习控制已有机制 |
| PAPER_CFAST | 5G Configured Grant Scheduling…，DOI 10.1016/j.comcom.2024.107930 | CG周期协调方法参考，不直接补齐本项目链路/时序参数 |

原G2新增五项来源，当时共17项；本轮再登记V2选择记录，当前18项；原件保存于execution_20260930，SHA-256及下载URL以JSON为准。

| source_id | 资料及版本 | 使用范围 |
|---|---|---|
| STD_NR_38214_1640 | TS38.214 V16.4.0，ETSI完整PDF | §6.1.4.1/表5.1.3.1-1 MCS12 Qm4 R434；§6.4表6.4-2能力2 μ1 N2=5.5；§5.2.2.1的DL CQI参考目标只是选p=0.1的动机 |
| STD_NR_38212_1640 | TS38.212 V16.4.0，ETSI完整PDF | §6.2.1小TB CRC16条件；不是6GR最终编码方案 |
| STD_NR_38213_1640 | TS38.213 V16.4.0，ETSI完整PDF | §10.2、§11等NR控制监测和TDD符号机制背景；未从中声称统一UL ACK RTT |
| IEEE_ETHERNET_20220622 | IEEE802.3公开技术贡献，2022-06-22 | 64byte最小帧、8byte前导/SFD、12byte IFG及100Mbps例；有线帧预算材料，非Rel20或完整IEEE合规证明 |
| STUDY_G2_BASELINE_1 | G2_BASELINE_ASSUMPTIONS.md V1.0 | 明示首版值、适用条件、替代范围和反例；研究选择不能改称标准或测量 |

NR PDF官方源：[38.214](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/16.04.00_60/ts_138214v160400p.pdf)、[38.212](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/16.04.00_60/ts_138212v160400p.pdf)、[38.213](https://www.etsi.org/deliver/etsi_ts/138200_138299/138213/16.04.00_60/ts_138213v160400p.pdf)；[IEEE技术贡献](https://www.ieee802.org/3/ad_hoc/ngrates/public/calls/22_0622_HPE/zhuang_nea_01_220622.pdf)。

新配置采用稳定编号；历史文档中的S编号仅在所属文档内解释。尤其旧表S04/S05分别指RAN4/TR38.914，而评估表S04/S05指TR38.914/TS38.211，二者不能混用。参数P01～P36也不等于评估正文中的论文P编号。

schema_version=2采用六类：standard_explicit（标准/研究稿明确给出，仍保留Draft性质）、standard_derived（有条件推导，必须记公式）、literature_value（论文值）、legacy_reused（原复现业务期限/CQF周期）、research_assumption（理由、敏感性与固定值标志）、unknown（不得启动需要该值的分支）。此前3gpp_given/derived_from_3gpp/literature_model分类名称已迁移；历史文件保留原快照。

TR38.960官方归档本次再次返回HTTP403，记录见`execution_20260930/source_retrieval.json`，仍未取得全文，不据其设参。TR38.760-5未在本次核查列表中取得，不据此断言不存在。原PDF和提取文本分别登记哈希，公式/表格以原件为准。

## 第一轮准备登记（历史编号及定位）

检索与核查日期：2026-09-30。本地证据目录：`../../docs/literature/standards/selected_20260929/`（从此文件所在docs目录计，相对仓库路径以配置中的source_files为准）。本地全文提取保留了工作稿文本及FFS/Editor’s note，原协议下载目录为`C:/Users/KPP/Desktop/3GPP协议/`。

| 编号 | 资料及状态 | 已核查的内容 | 使用边界 |
|---|---|---|---|
| S01 | TR 38.760-1 v0.5.0工作稿，R1-2606929请求endorsement | §5.1波形；§5.2 SCS/normal CP；4 GHz评价表的30 kHz；一组4 GHz、至少100 MHz评价假设中的`DDDSU`及S-slot `10D:2G:2U` | 工作稿研究结论与评价配置，非最终TS；该TDD模式不是20 MHz InF默认值，按1 ms业务直接复用还会产生零UL周期，项目只把其特殊时隙结构作为研究适配起点 |
| S02 | R2-2606038中的RAN2 6GR工作稿/会议记录 | §6.2.1 dynamic/configured grant、buffer/delay status；RAN2#132/133等竞争上行研究 | 对CG与竞争上行保留Further study/FFS；不推导原MCG-NOMA机制已确定 |
| S03 | TR 38.760-3 v0.6.0工作稿 | 6GR架构与RAN3研究背景 | 仅作架构参考，本课题不提出或更改标准桥接接口 |
| S04 | TR 38.760-4 v0.0.1工作稿 | RAN4研究状态 | 不拿早期稿作为完整商用RF要求 |
| S05 | TR 38.914 v20.0.0 | §5.1.10 InF边缘：32字节L2 PDU，1 ms，1−10^-5可靠性 | 无线评价要求，不能直接当作TSN应用端到端期限 |
| S06 | TR 21.916 v16.2.0 | Rel-16背景 | 对照原研究阶段，不替代具体NR机制定义 |
| S07 | TR 22.870 v20.0.0 | 6G场景与业务需求研究 | 场景研究不代表所有空口实现均已确定 |
| S08 | 上行联合流调度原论文与仓库参数表 | AoS、CMA-PPO、MCG-GF-NOMA、CQF及应用期限 | 5G-TSN方法基础/复现对象，不改写成6G论文 |
| S09 | [R16到R20_6G-TSN迁移深度分析报告.md](R16到R20_6G-TSN迁移深度分析报告.md) | 既有迁移思路与研究框架 | 属研究设计材料；具体标准主张逐项核查，不能当标准本身 |
| S10 | FDRS与JointFlow对照及虚拟队列创新评估_20260928.md | 队列状态、调度机制与贡献边界 | 既有阅读分析；后续实现仍需回到原文公式和假设 |
| S11 | [TS 38.211 v16.4.0](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/16.04.00_60/ts_138211v160400p.pdf)，NR规范 | 表4.2-1、4.3.2-1：μ=2对应60 kHz、每1 ms子帧4个14符号slot | 用于核查旧模型单位，不作为6G帧结构最终规范 |

## 官方状态核查

[3GPP FS_6GR规格列表](https://portal.3gpp.org/Specifications.aspx?WiUid=1080072&q=1)在核查时列出TR 38.760-1/-2/-3/-4及TR 38.960，均为Draft。网页只确认规格题目与状态；具体机制依据来自登记的本地工作稿。新闻页访问返回403，未据此写入无法核查的会议事实。

## 本地文本定位

- `38760-1-050_rm.txt`第159—175行：物理层、波形、SCS及normal CP；第1922—1925行附近的评价表含4 GHz、30 kHz、`DDDSU`和S-slot `10D:2G:2U`（行号随文本版本可能变化）。
- `SU`后继把上述特殊时隙结构改编为每1 ms重复`SU`，属于项目研究适配而非标准配置。S末端CB与数据是否可在不同RB上共存没有被上述来源固定，因此当前同时登记31 TB/ms频域正交共存上界和28 TB/ms CB独占S保守边界；两者都不得写成Rel-20默认。
- `R1-2606929_TR update.txt`第1—9行：工作稿来源、会议与请求endorsement。
- `R2-2606038.txt`第177—191行：上行调度与报告；第697—713行：竞争上行仍在研究及共享CG示例。后续版本可能改变行号，引用同时保留章节/原文关键词。
- `38914-k00.txt`第454行：InF可靠性要求。
- `reproduction/core/system_model_v3.py`第45—51、249—253行：原符号、代码slot及tti换算。

配置记录上述本地资料SHA-256，避免后续更新标准稿而未同步迁移清单。更新来源应形成独立提交并重新核查受影响M编号。

## 2026-09-30 G2续作外部核查（历史快照，随后已登记NR原件）

- [ETSI TS 38.214 v16.4.0](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/16.04.00_60/ts_138214v160400p.pdf) §6.1.4：NR PUSCH MCS 表及选表条件。当前只用来确认未来可替换的 NR 起点接口，没有把具体表行登记为6GR配置值；若选择表行，需保存全文/哈希并增加稳定 source_id。
- [3GPP FS_6G_Radio规格列表](https://portal.3gpp.org/Specifications.aspx?WiUid=1080072&q=1)及[TR 38.960详情](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=4472)：确认截至本日均为 Draft。38.960全文仍未取得，不据其推导 ACK、BLER 或 TBS 数值。

## G2首版逐参数来源

原29项必要缺口的值、单位、来源类别、选择理由、敏感性和fixed_in_baseline标志见study_profile、G2_MODEL_DECISIONS及execution_20260930/G2_parameter_closure.json。20byte来自TR38.914 §5.1.10的应用示例，12byte由32−20推导；period4ms和bandwidth20MHz取C-FAST §6；应用1ms与CQF125us是legacy_reused。Qm/R/CRC/CP/DMRS/UE准备有条件复用NR组件；UL日历、资源子集、快解码/可靠反馈、转送、p/iid、单跳CQF/门控/缓存与理想观测明确属于研究选择。该跨资料组合是新研究基线，不冒充复现任一论文全配置。

## 2026-10-01 G3独立来源适用条件勘误（当前优先）

未新增/替换来源原件，source_registry仍17项，PDF/文本/已登记假设V1.0哈希不变。
重新核对STD_NR_38214_1640 §6.4印刷页150–151：能力2/mu1 N2=5.5；d2,1=0只在首PUSCH符号DMRS-only，否则1。冻结每PRB18dataRE、两符号预算意味着首符号至少6dataRE，旧6028ticks归因为standard_derived不成立；正确有条件复用(5.5+1)*1096=7124ticks。
NR原公式以相关PDCCH结束为起点；本研究将其复用到应用/反馈准备的映射仍需研究假设限定，不称普适实测延迟。当前配置纠正这一条件项，并撤回G2通过；原0.5/1ms账本仅历史数值算术成立。

STD_NR_38214_1640 §6.1.4.2→§5.1.3.2/Table5.1.3.2-1另用于独立NR小TBS量化诊断：Ninfo'=272，TBS272bit（CRC前），冻结RE-budget扣CRC后258bit。14bit定义/量化差异不替换当前研究模型。
STD_NR_38211_1640 §4.1/5.3.1用于独立推导Ts及normalCP精确tick日历，避免slot/14和us级舍入。

STUDY_G2_BASELINE_1 V1.0原件保持历史不可静默改写；其他已选研究假设仍适用，其中旧6028来源推导及0.5/1ms可行性段被[阶段3报告](STAGE3_MANUAL_VERIFICATION.md)§4–5取代。[当前G2_review](execution_20260930/G2_review.json)为失败证据；旧通过凭证在冻结快照。没有把p0.1或两败0.01升级成可靠性达标证明。

## G2联合闭合V2（当前优先，旧G3撤回已归档）

新增STUDY_G2_RECLOSURE_2 / G2_RECLOSURE_ASSUMPTIONS_V2.md / V2.0，研究记录、原件路径与SHA以source_registry.json为准。它替代V1.0的资源日历/容量选择/准备映射；旧V1、标准PDF、论文原件字节均不改。
UE准备现拆两项：nr_preparation_bound_ms=7124ticks为TS38.214 §6.4标准能力条件推导；ue_preparation_ms同值为将该预算用于生成/反馈后每次准备的研究应用，不是所有CG/6G固定实际时延。d2,1=1，capability2须processingType2Enabled，零额外延迟/TA、单carrier/同SCS等typed条件显式检查。
TS38.214 §6.1.2.1/Table6.1.2.1-1（印刷页112–113）支持normalCP mappingB所选S7/L2、S5/L2，自定义time-domain行SLIV21/19，K=1；不称默认表/盲重复。TS38.211 §6.4.1.1.3映射B首DMRS l0=0（印刷页74–76）。TS38.213 §11.1（印刷页127–128）支持common flexible符号按对应指示收发；局部U/D/G计划不是静态RRC slot-format。
非均匀UL日历与12PRB/25%信息余量准则都标research_assumption。25%是工程研究准则，不声称标准/论文给出；其最小整数12PRB带来350bit预算/94bit spare。p=.1保持可替换压力坐标，归V2研究假设，不从DL CQI target推导UL校准，也不降低p修理deadline。
20byte/4ms/1ms及CQF125us/100Mbps/1包buffer/gate未改；1.5ms仅无业务来源的反事实、2ms只属于原另一应用类别，均不选本核心流。所有理由/单位/敏感性/fixed_in_baseline在当前study_profile及V2记录。
本轮没有获取或假装已取得TR38.960全文；既定有条件NR组件/研究服务抽象范围不变。
