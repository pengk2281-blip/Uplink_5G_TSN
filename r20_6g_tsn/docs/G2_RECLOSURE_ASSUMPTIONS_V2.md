# G2联合闭合研究假设 V2.0

日期2026-10-01。替代V1.0中资源日历、容量选择和UE准备映射；原V1.0保留历史。此文件只登记输入/理由/适用范围，不把G2或G3通过写成来源事实。

## 标准组件及条件

TS38.214 V16.4.0 §6.1.2.1/Table6.1.2.1-1允许normalCP mapping B的S/L组合；本研究选L=2、S=7或5，不采用默认表中不存在的配置冒称默认行。显式时域分配SLIV=21/19，每次K=1。反馈触发的独立再调度不是PUSCH blind repetition；本轮不实现完整CG激活或DCI编码。
TS38.211 §6.4.1.1.3的mapping B令首DMRS相对分配起点l0=0。取type1、single-symbol DMRS、1 CDM group without data、1layer、无hopping/transform precoding/UCI/PT-RS。首符号6个RE留给数据，每PRB总18dataRE，因此d2,1=1。
TS38.214 §6.4/Table6.4-2：DL/UL同30kHz、UE capability2且processingType2Enabled=true、单carrier、无BWP/载波切换、无shared-spectrum额外等待、无PUCCH重叠、TA=0。N2=5.5，标准能力条件预算(5.5+1)*1096=7124ticks。nr_preparation_bound_ms标standard_derived；ue_preparation_ms标research_assumption，以同一预算保守用于每次应用生成/反馈后的准备。这不是标准规定所有CG/6G实现的实测固定延迟。改变上述条件必须重新推导，不能靠重新贴标签绕过下界。

## 日历与控制范围

保持30kHz、0.5ms NR slot，normalCP精确时基30720ticks/ms。每1ms两个显式静态服务机会：slot0 symbols7–8 [7688,9880)，slot1 symbols5–6 [20856,23048)，均12PRB。
TDD公共符号按全flexible研究条件，局部U/D是资源计划，G是未占用flexible/guard，不把GG...UD...当作静态RRC slot-format。依据TS38.213 §11.1，flexible符号可按相应DCI用于收/发；不与固定DL/UL公共符号冲突。
初传授权可预先公开：上一周期slot1 DL8–9结束于相对生成-4384ticks，K2=1指向slot0 S7；首UL距该控制结束12072ticks>=7124。仍从生成重新计7124ticks的应用准备。
首失败解码后slot0 DL10–11反馈/重授权，结束13168ticks，K2=1指向slot1 S5，间隔7688ticks>=7124。每次先完成解码、再反馈、再UE准备，不能用未来失败结果预传。UE与gNB收发之间至少留1个未占用符号；零TA/传播附加量、可靠控制及每次2symbol反馈是研究假设，不是实物RF/CORESET容量认证。
不要求一条标准single-CG RRC配置自动生成非均匀窗口；沿用既定scheduled/configured服务日历抽象，静态公开资源，不引入动态等待优化、多CG激活动作或完整HARQ。
窗口间隔为13168/17552ticks，0.4286458333/0.5713541667ms。scheduling_interval_ms=0.5只表示名义平均周期/机会数，不保证每个相邻间隔0.5ms；calendar_spacing_model=explicit_nonuniform，所有决策以完整日历为准。

## 业务与容量选择

20byte应用+12byte抽象无线L2开销=32byte PDU，period4ms、phase0、deadline1ms、单流严格周期不变。CQF cycle125us、phase0、100Mbps、84byte wire预算、每buffer1包、gate1包/cycle不变。
保持MCS12 Qm4/R434/1024、2symbol、6RE/RB overhead及CRC16。不改变编码率、包长、分包或TB映射来保留重传。
资源规划独立于时延：明确研究容量余量准则为扣CRC后的信息预算>=1.25*PDUbit。25%是预先声明的工程研究准则，不来自3GPP。取满足准则的最小整数PRB；11PRB预算319bit<320bit，12PRB预算350bit>=320bit，故选12，而非最低9PRB或任意增加带宽。资源占用4.32MHz<20MHz，仅1包/TB；94bit余量不变成第二包。+1byte payload、+1RE/RB overhead的数值容量仍可承载1包；后者需另登记额外开销，不冒称当前DMRS派生仍为7RE。
增加PRB不能据此降低BLER，没有链路校准也不把容量余量当可靠性证据。

## 时延与失败范围

decode1096、feedback2192、forward1536ticks、每次prep7124不压缩；deadline完成<=30720ticks，CQF严格晚于入队的批次边界，批次周期末记完成，序列化不重复加。
首传19200ticks=.625ms；一次反馈重传30720ticks=1ms。后者期限余量仍0，是明示理想同步研究见证，非抖动鲁棒界；CQF retry entry25680距26880有1200ticks=39.0625us，strictly<1200；最大额外整数延迟1199ticks。
参数p仍配置化，首版选择0.1作为刻意的压力点，**不从NR DL CQI target推导UL真值**。没有新校准依据，不改成0.01来提高按期率。范围{1e-5,1e-3,1e-2,0.1,0.2}；iid/无合并/可靠反馈为研究假设，后续所有策略共享相同轨迹与信息权限。
无线每次成功率1-p；全部生成包按期率在这两条合法路径及iid假设下1-p^2；最多2次最终交付率也为1-p^2仅因所有允许成功路径都在deadline内，不代表无限重试/晚重传。p=.1对应.99，未交付.01，绝不证明HRLLC。

## 候选与未选方案

A：保留旧6–7窗口、1ms、不重传，修正准备7124后首传1ms，p=.1条件按期.9；可做诊断对照，零时延余量且放弃期限内重试。
B0：统一移至每slot7–8，首传.625ms，但重传1.125ms，失败。
B1：slot0 7–8、slot1 5–6且9PRB，.625/1ms可行但仅2bit容量余量；不满足本研究25%容量准则。
B2（推荐）：同B1日历、12PRB，.625/1ms，不压缩处理，保留业务/CQF，具有94bit容量与39.0625us CQF入口余量。
C：旧日历放宽1.5ms可让重传等号通过，但1.5ms不是当前注册业务类别，拒绝首版；2ms来自原另一应用类别，可作为将来明确不同业务的场景，不改变本1ms核心流来验收。
一个slot内可以出现多个独立合法PUSCH窗口，但从phase0生成、7124准备与给定反馈/再准备时长出发，本包的重传ready20292已在slot1；不得把同slot多机会自动当本包可重传。没有创造6G超短slot。

## 验收范围

G2须检查typed条件、准备派生/研究应用两项、S/L与CP日历、TDD/控制不重叠、资源容量与选定余量、所有允许成功路径、deadline/CQF严格边界、周期突发/有限buffer、来源哈希与全部测试。max_attempts=1时不能硬要求重试可达，也不能把p平方；max_attempts>1则每条允许路径均须满足deadline。
G2通过后立即对当前配置重跑既定G3五组；独立计算不得读G2结果来构造预期值。G4–G8本轮不实施。
