# 当前执行来源登记

更新日期：2026-09-30。执行检查的唯一来源表为[配置来源登记](../configs/source_registry.json)，记录仓库内全文/原件路径、版本、状态和SHA-256。原始本地DOCX/PDF路径与哈希分别保留在`assessment_20260930/local_inventory.json`与`paper_inventory.json`。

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

新配置采用稳定编号；历史文档中的S编号仅在所属文档内解释。尤其旧表S04/S05分别指RAN4/TR38.914，而评估表S04/S05指TR38.914/TS38.211，二者不能混用。参数P01～P36也不等于评估正文中的论文P编号。

证据类型`3gpp_given`可表示研究稿明确给出的事实，不意味着冻结TS。`derived_from_3gpp`记录推导式；`literature_model`是论文建模值；`research_assumption`需动机及敏感性说明；`unknown`不能启动相应模型。

TR38.960官方归档本次再次返回HTTP403，记录见`execution_20260930/source_retrieval.json`，仍未取得全文，不据其设参。TR38.760-5未在本次核查列表中取得，不据此断言不存在。原PDF和提取文本分别登记哈希，公式/表格以原件为准。

## 第一轮准备登记（历史编号及定位）

检索与核查日期：2026-09-30。本地证据目录：`../../docs/literature/standards/selected_20260929/`（从此文件所在docs目录计，相对仓库路径以配置中的source_files为准）。本地全文提取保留了工作稿文本及FFS/Editor’s note，原协议下载目录为`C:/Users/KPP/Desktop/3GPP协议/`。

| 编号 | 资料及状态 | 已核查的内容 | 使用边界 |
|---|---|---|---|
| S01 | TR 38.760-1 v0.5.0工作稿，R1-2606929请求endorsement | §5.1波形；§5.2 SCS/normal CP；4 GHz评价表的30 kHz | 工作稿研究结论与评价配置，非最终TS |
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

- `38760-1-050_rm.txt`第159—175行：物理层、波形、SCS及normal CP；第1874行等评价表含4 GHz/30 kHz。
- `R1-2606929_TR update.txt`第1—9行：工作稿来源、会议与请求endorsement。
- `R2-2606038.txt`第177—191行：上行调度与报告；第697—713行：竞争上行仍在研究及共享CG示例。后续版本可能改变行号，引用同时保留章节/原文关键词。
- `38914-k00.txt`第454行：InF可靠性要求。
- `reproduction/core/system_model_v3.py`第45—51、249—253行：原符号、代码slot及tti换算。

配置记录上述本地资料SHA-256，避免后续更新标准稿而未同步迁移清单。更新来源应形成独立提交并重新核查受影响M编号。
