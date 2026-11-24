# 阶段3独立手算：G2联合闭合V2

日期2026-10-01。当前配置single_periodic_UL_CQF_1ms_v2。正式状态以G2_review、G3_review及stage_status哈希为准；本报告说明当前独立算术和适用条件。勘误前失败报告、脚本、凭证/配置完整保存在artifacts/reclosure_v2/entry，最初错误6028配置仍在artifacts/stage3/frozen_G2；不得用旧passed凭证替代当前验收。

## 1. 实际起点与独立性

本轮进入时G1=true、G2/G3=false，54测试通过，81字段扩展前为70字段/59已选/11暂缓，18来源扩展前为17；已撤回的证书不继续使用。八阶段与既定五组定义不变，本轮仅G2重新闭合及G3重验，没有阶段4代码。

当前81字段、70项已选、11项deferred_after_G2。新增11项只显式化既有NR准备/DMRS条件、标准能力预算与研究应用的区别、非均匀日历及容量规划准则，不扩展到新无线/信道机制。18来源，新增STUDY_G2_RECLOSURE_2 V2.0；旧标准PDF和假设V1原件不变。

[独立工作表](../verification/stage3_independent.py)只导入标准库，以Fraction读取当前JSON值，重新推导时基、RE预算、NR能力条件和事件账本；CQF用枚举严格下一边界，不调用g2_models。先写independent_calculations，再在[后置比较器](../verification/validate_stage3.py)调用helper及读取绑定当前配置的G2凭证。G3不能从历史配置算一遍而认证新配置，不能用hardcoded通过标志替代条件断言。

每个非整数有精确分数、50位十进制、浮点显示。JSON最短小数文本与其round-trip binary64是不同有理数：检验实际binary64至精确整数tick的误差<=半ULP，且round-trip同值；另存JSON文本误差，不能把两类序列化误差混作物理时延。1us/1tick差别不会被该容差吞掉。

## 2. 来源条件与准备预算

TS38.214 V16.4.0 §6.4/Table6.4-2（印刷页150–151）：N2=5.5适用于capability2/mu1且processingType2Enabled；首PUSCH仅DMRS时d2,1=0，否则1。
TS38.211 §6.4.1.1.3：mappingB首DMRS相对分配l0=0；type1 single-symbol、1个CDM group without data共6RE/PRB。首符号12RE中6为数据，两个符号共18dataRE/PRB，故d2,1=1。
nr_preparation_bound_ms=(5.5+1)*(2048+144)*2^-1 Ts=7124ticks=1781/7680ms≈0.23190104166666667ms，标standard_derived。
ue_preparation_ms同值标research_assumption：把NR从相关PDCCH结束的能力约束预算用于每次生成/反馈后的应用准备。没有把它称作所有Rel20/6G CG的固定实测延迟。
显式条件为DL/UL30kHz、单carrier、1layer、capability2 enabled、无transform precoding/hopping/BWP切换/PUCCH重叠/UCI/PT-RS/载波切换/shared-spectrum额外等待、TA=0。typed条件或源公式不匹配即拒绝；6028即便改标研究假设也不能在这个reuse分支绕过7124下界。

## 3. 六组候选（有限手算，不是搜索或大规模实验）

完整输入、结果及可复跑入口：[candidate_comparison.json](../artifacts/reclosure_v2/candidate_comparison.json)，python -m r20_6g_tsn.verification.evaluate_g2_candidates。

| 候选 | deadline | UL符号（slot0 / slot1） | PRB | 期限内重传 | 首传完成 | 重传候选完成 | 容量余量 | 选择/风险 |
|---|---:|---|---:|---|---:|---:|---:|---|
| A | 1ms | 6–7 / 6–7 | 9 | 否 | 1ms | 1.5ms，仅反事实 | 2bit | 单次即可验收，p=.1按期.9；薄容量/CQF、零最终余量 |
| B0 | 1ms | 7–8 / 7–8 | 12 | 不可 | .625ms | 1.125ms | 94bit | 统一后移不足，拒绝 |
| B1 | 1ms | 7–8 / 5–6 | 9 | 是 | .625ms | 1ms | 2bit | 时序可行，但不满足所选容量规划余量 |
| **B2** | **1ms** | **7–8 / 5–6** | **12** | **最多一次** | **.625ms** | **1ms** | **94bit** | **推荐；保留业务/CQF/处理时延，最早合法机会，最小资源满足容量准则** |
| C1 | 1.5ms | 6–7 / 6–7 | 12 | 算术可达，不获业务许可 | 1ms | 1.5ms | 94bit | 1.5ms无当前业务类别来源，拒绝首版 |
| C2 | 2ms | 6–7 / 6–7 | 12 | 是 | 1ms | 1.5ms | 94bit | 原另一个应用类别有2ms来源，但不改变本1ms核心流 |

A/B1用最低容量准则0作对照，不隐瞒与推荐25%规划准则不同。C1明确是假设反事实，不能把legacy_reused标签从1ms复制过去当业务支持。C2不伪称当前1ms业务失去可行性。先选保留业务的合法日历，容量选择独立于时延，不根据p下调来凑按期率。

## 4. 时基、UL日历与控制可行性

Ts=64/(480000*4096)s=1/30720000s，1ms=30720ticks，1tick=25/768us。
mu1符号有用1024ticks，短CP72、slot首符号长CP88；每slot1112+13*1096=15360ticks=.5ms。
TS38.214 §6.1.2.1/Table6.1.2.1-1允许normalCP mappingB所选S7/L2和S5/L2；SLIV分别21和19，自定义时域行，非默认表行。每次K=1，反馈触发再调度不是blind repetition。

冻结V2窗口：slot0 S7/L2 [7688,9880)，slot1 S5/L2 [20856,23048)，1ms重复，PRB0..11。
间隔13168/17552ticks≈.4286458333/.5713541667ms，均值15360ticks=.5ms。
scheduling_interval_ms明确是名义平均值；calendar_spacing_model=explicit_nonuniform，实际等待只从日历求，不再假设每个gap相等。

为什么这不是任意选窗口：准备7124已经错过旧S6起点6592；下一完整CP边界S7为7688，所以首机会不能按旧位置提前。首次NACK后ready=9880+1096+2192+7124=20292；slot1 S4起点19760仍过早，下一完整边界S5=20856，故选S5。生成phase0下首次失败重传ready已晚于slot0结束15360，同slot更多机会不能用于本包该次重传；标准不要求每次一定等完整下一slot，约束的是ready和合法S/L。
**在保持这组处理/业务/2symbol/phase0/CQF参数下，这个最早链的应用完成仍恰好1ms，无法宣称额外125us最终余量。**

公共TDD符号选all-flexible研究条件，依据TS38.213 §11.1可用相应DCI指示收发；本地U/D是已发布服务/反馈计划，G为未占用flexible或guard，不把GG...UD...称静态RRC合法slot-format。
slot0 UL7–8、unused9、DL10–11；slot1 UL5–6、unused7、DL8–9，各方向切换留至少1空符号。没有D/U同时占用。单UE重叠机会即便RB不交叠也拒绝。
初传授权可提前公开：上一周期slot1 DL8–9结束相对本生成-4384ticks，K2=1调度本slot0 S7；间隔12072ticks>=7124；仍从生成起重新计应用准备。
首败后的反馈/重授权结束13168，K2=1指向slot1 S5；间隔7688ticks>=7124，且应用重准备ready20292<=20856。
这是标准允许的时域/处理组件与静态服务抽象，**不是已经实现完整single-CG RRC、CORESET/DCI编码或HARQ协议**。可靠控制、decode预算包含当前抽象结果/控制准备、无其他控制排队、零附加传播/TA和RF空符号预算均为明确研究范围，未来物理实现须复核，不能转为测量保证。

## 5. 无线容量独立推导

12PRB*2symbols*12RE=288RE；
12*(24-6)=216dataRE；
216*Qm4=864codedbit；
864*(434/1024)=366.1875=5859/16info bit；
floor366-CRC16=350bit；
PDU=(20+12)*8=256bit；
floor(350/256)=1packet，spare94bit=36.71875%PDU，最大完整应用31byte。
25%规划准则是research_assumption，不是标准数字：
Bdata>=1.25*256=320bit。11PRB仅319bit，12PRB350bit，因此12是满足准则的最小整数资源；4.32MHz占用<20MHz文献带宽。不加MCS/符号、变packetization或改20byte业务。
payload+1byte的264bit仍能装1包。若额外开销+1RE/RB，204dataRE→816codedbit→floor345.84375−16=329bit仍1包；该额外开销须另登记研究记录，不把7RE冒称当前DMRS推导。
NR小TBS只诊断：n=3，Ninfo'=8*floor(366.1875/8)=360；TS38.214 Table5.1.3.2-1给TBS368bit（CRC前），与抽象350相差18bit，二者均1个PDU。不替换RE-budget，不用增加PRB推定更低BLER。

## 6. G3-1/2：完整逐段账本

生成时刻0；每次prep7124、TX2192、decode1096、feedback2192、forward1536均未压缩。成功转送不等待返回UE的ACK。

### 首传成功

| 段 | ticks | us（显示值） |
|---|---:|---:|
| initial_UE_preparation | 7124 | 231.901041666667 |
| UL_alignment_wait_1 | 564 | 18.359375 |
| UL_transmission_1 | 2192 | 71.3541666666667 |
| decode_1 | 1096 | 35.6770833333333 |
| forwarding | 1536 | 50 |
| CQF_wait | 2848 | 92.7083333333333 |
| CQF_cycle_accounting | 3840 | 125 |

总和=19200ticks=5/8ms，float=0.625ms；deadline margin=11520ticks=375.0us。
gateway=12512ticks，CQF boundary=15360ticks，completion=19200ticks。

### 一次反馈重传后成功

| 段 | ticks | us（显示值） |
|---|---:|---:|
| initial_UE_preparation | 7124 | 231.901041666667 |
| UL_alignment_wait_1 | 564 | 18.359375 |
| UL_transmission_1 | 2192 | 71.3541666666667 |
| decode_1 | 1096 | 35.6770833333333 |
| NACK_feedback | 2192 | 71.3541666666667 |
| retry_UE_preparation | 7124 | 231.901041666667 |
| UL_alignment_wait_2 | 564 | 18.359375 |
| UL_transmission_2 | 2192 | 71.3541666666667 |
| decode_2 | 1096 | 35.6770833333333 |
| forwarding | 1536 | 50 |
| CQF_wait | 1200 | 39.0625 |
| CQF_cycle_accounting | 3840 | 125 |

总和=30720ticks=1ms，float=1.0ms；deadline margin=0ticks=0.0us。
gateway=25680ticks，CQF boundary=26880ticks，completion=30720ticks。

首传准备7124→等待564→UL7688–9880→解码10976→gateway12512→CQF15360→完成19200。
首次失败解码10976→NACK就绪13168→重准备20292→等待564→UL20856–23048→decode24144→gateway25680→CQF26880→完成30720。
重传成功ACK就绪26336，gateway25680早于ACK，转送不被ACK无理由阻塞。两次失败则无完成时刻，不虚构第三条成功路径。
各段独立和精确等于completion-generation；CQF_wait只覆盖入队至批次边界，cycle-accounting覆盖该批次服务周期。6.72us线速序列化包含在125us周期内，不另加造成双计。
1ms路径精确为1/1ms、float1.0ms、30720ticks，margin0；deadline定义<=，不是<。没有把999.x或1000.x舍入为1000。

## 7. G3-3：CQF能力、突发与边界

CQF保持C3840ticks=125us、phase0、100Mbps、每轮转buffer1包（至少2buffer位置）、gate1包/cycle。
20byte payload以Ethernet最小64byte帧+8byte前导/SFD+12byteIFG计84byte=672bit。125us提供12500bit，物理floor(12500/672)=18包；实际gate/buffer限制1包/cycle=8000pkt/s。6.72us序列化<125us，不复用无线12byte开销。

无线成功最大2000pkt/s，但不仅比平均：最小入口间隔13168ticks≈428.6458333us>2C=250us，任何125us入口周期最多1包，前包在下一包前排空。峰值buffer1包、额外空位0，radio burst安全只限单流/无背景/固定decode和forward/无jitter。
无线资源扩到18PRB可能使1TB承载2包；validator按实际包数而非只数UL窗口检查CQF突发，不允许偷偷用8000平均服务率掩盖buffer1包。

原CQF入口余量104ticks已改善：首传2848ticks≈92.7083333us，重传1200ticks=39.0625us；严格入批条件仍是entry<boundary，最大附加整数delay1199ticks≈39.0299479167us。
重传边界26880：entry26879→完成30720按期；entry26880/26881→下批完成34560=1.125ms失期。非闭区间“可用1200ticks”，1200就跳批。

## 8. G3-4/5：资源、deadline及分母

两个给定请求同时使用首机会与同RB，冲突；即便同UE换不相交RB，重叠CG/服务机会仍禁止；半开[start,end)相接不重叠。
两PDU512bit>350bit，不能在同一TB装两包。若明确分配首/第二机会，两个包的首传成功分别.625/1ms；未分配者必须等待，不能并发硬塞。这里只验证给定分配/冲突拒绝，不声称已经实现多流仲裁或公平baseline。
反馈、attempt_id或重复ACK不新增业务packet_id，完成只计一次；去重是合同，实际事件实现留在阶段4。

绝对deadline生成+30720：完成前1tick、相等、后1tick、未交付对应True/True/False/False。4个生成包分母4、按期2；不能删除尾包或未完成包成2/2。业务4ms周期不等于1ms deadline，packet不等于TB，slot不等于CQF周期；bit/byte换算8，ms/s换算1000。

## 9. 失败概率与可靠性定义

p=.1保留为可替换压力坐标，不是NR DL CQI target推导出的UL MCS12真实BLER。没有校准依据，不下降至.01换取好看的可靠性。
无线单次成功1-p=.9。iid、无软合并、可靠反馈、最多2次且两条合法成功路径均<=deadline时：
E[A]=1+p=1.1，lambda250pkt/s，平均275attempt/s、最坏500，无线2000；PRB-symbol平均6600、最坏12000、可用48000/s。
P(first success)=.9，P(first fail/second success)=.09，P(two failures)=.01；条件按期概率.99，平均247.5pkt/s成功进入CQF。最终交付率在这个有限2次政策里也为.99仅因成功路径都按期；未建模无限/晚重传，不将它们当按期。
A仅1次时按期1-p=.9、平均250attempt/s，不能仍平方。C迟交付即使最终成功也不得在1ms指标计入。p=.2时两次合法路径条件按期.96，时序不变。
**以上均不是HRLLC/URLLC可靠性达标证明**；IID假设破坏时p^2无效，增PRB也未校准p。后续baseline/RL必须共享日历、误码参数/轨迹及允许信息权限。

## 10. 最小扰动及尚存风险

原0最终余量保留为显式风险：CQF相位+1us使总时延1001us；附加最终处理+1us也失期。forward+1us与prep+1us可由等待吸收；forward达到1200ticks则跳到1125us。UL整体+1us、decode/feedback+1us的连续算术可暂时吸收，但不匹配冻结CP/反馈窗口，不能当合法日历。
容量payload+1byte/额外overhead+1RE不再立即掉至0包。最小入口间隔还高于2C；仍不能容忍同周期第二来源突发，buffer峰值无额外空位。
合法最早链在保持给定处理和CQF规则时恰好1ms，**不是现实任意相位/抖动硬界**。适合作为明确理想同步的调度研究起点；阶段4/后续敏感性要保留失败和严格相位行为，不能学习/评估各自用不同边界。

## 11. 交叉验证、测试和门槛

五组判定均来自实际条件断言：单包、反馈重传、CQF边界/突发、同资源两包、deadline等号/尾部。
47项独立断言，70项unittest；新增16项具体反例防止来源重标逃逸、disabled capability2、错误DMRS/能力条件、非均匀冒充均匀、同UE不交叠RB同时发送、11PRB容量余量不足、单次却用p^2、把p当标准、无业务来源1.5ms以及CQF1200刻度边界。
当前G2重新验收成功后，立即由G3重新读取**当前**配置并与绑定当前配置的G2证据对照，容量/事件时刻整数差值0；Decimal helper表示的有限/循环小数差单列，容差仅<=1e-25ms，不忽略一个tick。
正式结果链接：[G2_review](execution_20260930/G2_review.json)、[G3_review](../artifacts/stage3/G3_review.json)、[精确计算](../artifacts/stage3/independent_calculations.json)。来源/G1合同重核、配置/验收/测试/原件哈希均绑定；旧文件改动会撤销当前通过。原10份源码与进入快照一致。

G2规则已强化：所有来源条件匹配、正确NR bound与研究应用、合法S/L/CP及TDD控制、单位/容量/余量、首传及所有允许重传完整路径、业务deadline类别、CQF严格边界/平均/突发/buffer、全部测试；max_attempts=1不硬要求重传，也不能伪造p^2。
G2通过仅先允许重跑G3；G2/G3同时当前有效才具备阶段4进入条件。本轮不开始阶段4。之后按既定计划实现整数时基、业务/资源、无线/确认/去重、CQF事件及全生成分母指标，先固定服务/EDF；本轮没有这些模块或RL/虚拟队列修改。
