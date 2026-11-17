# R16→Rel20迁移执行记录

更新2026-10-01（G5定义修订轮）：**G1～G5=true，其中G5按G5-PAPER-v2重新通过，结论受[最新G5凭证](../artifacts/stage5/G5_review.json)哈希验证约束。** 采用用户授权的路线A，规则修改前已保存旧凭证。当前FDRS身份为论文级R20适配重实现，不是作者忠实实现；矩阵/奖励时钟未认证结论保持。新增15项验收反例测试，全量回归241项通过。见[明确修订记录](G5_ACCEPTANCE_REVISION.md)。本轮不训练、不修改算法/config/权重，阶段6未进入且本轮禁止启动。

## 1. 八阶段状态

| 阶段 | 当前状态 | 条件/产物 |
|---|---|---|
| 1 边界/来源 | **G1=true，当前重核** | G1_v2_reclosure_recheck：18来源、typed NR条件、服务抽象合同 |
| 2 参数联合闭合 | **G2=true，V2重新通过** | 70项selected、11暂缓，原29必要空值0；正确准备/日历/容量/重试组合 |
| 3 独立手算 | **G3=true，立即重跑通过** | 原定义五组均通过，47独立断言，当前配置与G2结果对照 |
| 4 最小模拟代码 | **G4=true，内核验收通过** | 12确定案例、106检查、G3五组逐tick复现；46新增/116总测试通过 |
| 5 公平baseline | **G5=true，按G5-PAPER-v2通过** | FIFO/EDF及FDRS A/B+R1完整条件实现；作者fidelity仍false，与G5准备状态分开 |
| 6 无虚拟队列RL | 未开始 | G5后 |
| 7 迁移验证 | 未开始 | G6后 |
| 8 创新接入 | 未开始 | G7后 |

原10份R16源码哈希完全不变。阶段4内核及冻结证据未修改；前一实现轮新增baseline/adapter/scenario/experiment/tests及optional baseline_training并重训FDRS。本语义取证轮只增加验证、测试和证据报告，没有修改该算法或继续训练；自己的RL、Joint CMA-PPO及创新虚拟队列未接入。旧严格语义门槛下阶段6条件未满足；当前技术前置条件以G5-v2凭证判断，本轮仍不启动阶段6。

## 2. 前轮G2重新闭合起点与来源纠正（历史记录）

本轮重新完整读取最新进度/索引/G2决策/来源/配置/G2与G3凭证/独立报告与代码及测试。进入时G1=true、G2/G3=false，54测试通过，原29项空值已闭合但1项联合可行性阻塞。没有继续用撤回的G2结论。
先逐字节保存22个当前输入/报告/脚本/凭证及manifest到artifacts/reclosure_v2/entry，不覆盖最初V1快照。

TS38.214 §6.4首符号DMRS-only时d2,1才为0；mappingB/type1/1CDM group首符号有数据，因此1。原6028不能通过。
当前拆分nr_preparation_bound_ms=7124ticks为有条件标准能力预算，ue_preparation_ms同值是从生成/反馈后每次复用的研究假设。DL/UL30kHz、capability2 processingType2Enabled、单carrier、无额外切换/UCI/PT-RS/TA等typed条件显式验证；不是所有CG/6G固定实测延迟，也不能重新贴研究标签绕过源条件。
本轮追加STUDY_G2_RECLOSURE_2 V2.0，当前18来源；旧17原件字节不变。V2研究记录与SOURCE_REGISTER说明新增值/理由/敏感性，原G2_BASELINE_ASSUMPTIONS仅保留历史适用部分。

## 3. 联合候选及选择

六组有限手算详见[当前独立报告](STAGE3_MANUAL_VERIFICATION.md)及candidate_comparison.json，可由evaluate_g2_candidates重复复核：

- A：1ms/旧6–7/无重传，首传1ms、p=.1条件按期.9；可运行对照，但容量和CQF薄。
- B0：统一每slot7–8，首传.625ms、重传1.125ms，拒绝。
- B1：slot0 7–8、slot1 5–6、9PRB，.625/1ms，但容量仅2bit。
- **B2推荐并冻结：同非均匀日历、12PRB，首传.625ms、一次重传1ms，保留20byte/4ms/1ms及全部CQF/处理预算。**
- C1：1.5ms缺当前业务类别依据，仅反事实；C2：2ms有原另一个应用类别来源，但不改变本核心1ms流，未选。

首机会S7是prep7124之后首个完整CP边界；retry_ready20292之后首个边界为slot1 S5=20856。没有人为压缩处理或创造6G超短slot，首次重传不能在slot0内完成准备。
容量采用明示研究规划>=25%PDUbit信息余量，12为满足准则的最小PRB整数：11仅319bit<320，12为350bit。25%不是标准值，也不据扩PRB降低p。

## 4. 当前完整路径、容量及指标

1ms=30720ticks。UL[7688,9880)、[20856,23048)每1ms重复，cyclic gaps13168/17552ticks，nominal_mean .5ms不等于每个gap；calendar_spacing_model=explicit_nonuniform。
初传准备7124→UL7688–9880→decode10976→gateway12512→CQF15360→完成19200=.625ms。
首敗NACK13168→重准备20292→UL20856–23048→decode24144→gateway25680→CQF26880→完成30720=1ms。反馈从decode后起算、每次再准备，成功转送不等UE ACK。
首传余量11520ticks=375us；重传余量0ticks。没有单位、重复记账或舍入把迟到路径改按期。

资源288RE→216dataRE→864codedbit→366.1875info→floor366−CRC16=350bit→1个256bit PDU，spare94bit。NR小TBS诊断368bit（CRC前），与350bit抽象预算差18bit，均1包，模型不替换。
CQF125us/phase0/100Mbps/84bytewire/每buffer1包/gate1不改：物理18包/cycle，承诺8000pkt/s。无线2000、业务250、平均275/最坏500attempt/s。最小入口428.645833us>2C250us，任意周期最多1包，峰值buffer1、空位0，突发成立。
retry CQF准入余量1200ticks=39.0625us，严格<1200，整数最多1199；达到边界即完成1125us。首传入口余量2848ticks。

无线单次成功1-p=.9；iid且两条允许成功路径均按期时，全生成包条件按期率1-p^2=.99，有限2次最终交付亦.99仅因没有允许晚成功路径。两败.01未交付不删除分母。p=.1仍是可替换压力坐标，非UL校准/HRLLC达标；max_attempts1必须用1-p，不继承p^2。p=.2测试时条件按期.96。

## 5. G2/G3验收与代码变化

G2新条件检查typed来源、d2,1/NR能力预算与应用复用、合法S/L/CP及TDD/反馈/预授权/guard、单包容量及所选余量、首传和所有允许重传完整预算、注册业务deadline、CQF平均/周期突发/有限buffer、G1来源/原10源码/全部测试。不存在重传时无需强求其可达；若宣称允许重传则每条允许路径必须合法，不能只验一条路径。
阶段3calculator由只验证旧反例改为当前原始参数的通用有限工作表；std库独立推导后先写盘，再比较当前绑定配置的G2证据/helper。原脚本和失败结果已归档，未抹掉勘误。
参数schema新增11项显式条件/量纲记录，当前81字段。tests/test_g2_readiness改用当前配置，**删除历史错误预算研究标签的验收逃逸**；16项新增反例覆盖条件、非均匀日历、headroom、单次概率、CQF边界等。既有pure helper测试仍保留。
当前**70项测试全部通过；47独立断言通过；既定五组G3均通过**：
单包、一次反馈重传、CQF相位边界、同资源两包、deadline相等/超过。所有容量/事件整数差0。
G2 --write-evidence退出0，紧接G3 --write-evidence退出0；passed凭证绑定当前配置/代码/测试/来源/合同及原件哈希，G1/G2/G3当前有效。旧G2_parameter_closure是历史，当前值/条件使用G2_v2_parameter_closure.json。

## 6. 剩余风险与下一步

真正G2/G3阻塞：**0**。重传最终余量仍0、峰值buffer无空位、物理错误p未校准，是明确范围风险，不被掩盖成现实硬界。CQF phase/末端处理+1us失期，输入/相位/jitter变更须重新验收。
前轮结束时ready_for_system_model=true、G1/G2/G3=true，G4–G8=false，RL/训练false；本轮阶段4完成状态见下节。
本轮所有新增/修改均在r20_6g_tsn，原10源码、旧标准/论文原件及G2基础helper未改。

## 7. 阶段4本轮完成与G4

正式凭证：[G4_review](../artifacts/stage4/G4_review.json)，细则及API：[STAGE4_EVENT_KERNEL](STAGE4_EVENT_KERNEL.md)。阶段4按原方案实现timebase/config/traffic/resources/radio_service/cqf_service/event_engine及evaluation/metrics；不导入旧CTU/SIC空口。冻结配置/来源/G2/G3报告和凭证保持字节不变，不为实现方便调参。

- int时基：1ms=30720ticks；浮点转换只发生在加载前且不任意舍入。
- 21事件类型完整记录packet_id/tick/priority/state_before/state_after/detail；同刻优先级与固定packet_id仲裁可复跑，不依赖输入容器顺序。
- 首传19200ticks、一次重传30720ticks，prep/每次TX/decode/feedback/转送/CQF逐tick与G3一致；两败在26336结束尝试，未交付仍在分母。
- CQF严格边界26879→30720；26880/26881→34560；真实两轮转buffer、gate/链路/buffer约束和溢出计数。
- 同资源两包不能双占；同UE不交叠RB也冲突，不同UE共享RB冲突；拒绝不消耗attempt/outcome。
- 恰好期限的交付先于deadline检查；晚交付不被删除；观察截断finalized=false，尾部可恢复drain。
- 首版确定性True/False失败trace，不采随机数；p=.1保持来源范围，不能用短trace估计可靠性。

G3五组均复现，12个有限案例/106项检查全部通过，关键整数差0。新增46项测试，连同旧70项共116项全部通过，退出0。当前G1/G2/G3/G4=true，G5–G8=false，ready_for_rl_adaptation/ready_for_wireless_training仍false。原10源码、G1/G2/G3绑定输入及来源原件与进入快照一致。

未发现需要撤回G2/G3的公式/单位问题。重传最终余量0、CQF严格准入余量1200ticks、p未经校准和理想同步范围依旧保留；确定性模拟不证明实际URLLC达标。仅具备下一轮阶段5公平baseline迁移条件，本轮停止于G4。

## 8. 历史不混用

第一轮23测试，四条参数化链33测试，V1闭合52测试曾G2通过；独立G3发现d2,1条件错误后54测试/G2G3撤回；本轮V2联合重闭合70测试/G2G3重验通过。这些是连续证据驱动修正。
migration_profile中的17个宽泛null仍是历史缺口跟踪，不是当前运行输入；study_profile为唯一逐参数配置，不重复填另一套默认值。

## 9. 阶段5第一轮记录（170测试，历史）

详见[STAGE5_BASELINE_REVIEW](STAGE5_BASELINE_REVIEW.md)及[正式G5审查](../artifacts/stage5/G5_review.json)。进入时重新核查既定阶段5范围、原复现/扩展实现和两篇原PDF；19个方法/框架家族已按原论文、文献、学习、sanity和排除创新盘点，只有FIFO/EDF两种本轮策略完整可运行。13来源哈希单列baselines/source_manifest.json，不改变G1～G4绑定source_registry/SOURCE_REGISTER。

- 不修改G4源码，新增只拦截UL opportunity的ScheduledSimulator；不可变Context→Decision→共享ResourceBook/原准入handler。所有准备/解码/反馈/重传/转送/CQF/deadline/metrics仍由G4执行。
- FIFO按generation/ID，EDF按absolute deadline/generation/ID；整TB至多一包，候选非法/容量/资源/期限检查；只看当前local queue及已反馈结果，没有未来arrival/outcome/CQF真实状态。
- 同一11场景trace绑定profile/timebase，outcome按packet/attempt预生成；22回放含完整event/state/decision日志。seed0仅身份，无随机采样；超尺寸/多包/其他期限/CQF-only反例均明确标scope。
- 原首传19200ticks、retry30720ticks、CQF strict边界34560ticks、资源互斥、双失败/尾包/溢出分母保持。54新增测试加116既有共170通过；163 baseline检查和原106 G4检查通过。
- FDRS原文为DRQN/QMIX注入offset策略，不是固定队列排序。本轮实现Eq3矩阵组件；发现印刷右移与tau+m左移语义不一致，显式保留两版，未静默修补或编造优先级。原策略/权重本地未找到，接口明确不可执行。
- Joint Flow独立AoS hop-only准入判据与原函数32输入一致，只读gateway审计；边界处可判允许但真实CQF失期，因此没有把该判据改成UL排序/端到端保障。CMA-PPO/CTU等完整算法只做接口/语义差异盘点。
- G1～G4的87保护输入及原10源码前后哈希一致；冻结参数/原凭证未覆盖。未发现阶段4需修正的新问题；重传余量0、p未校准、理想同步等风险保持。

G5验收technical部分全部通过，但formal passed=false，入口native退出2。真正阻塞为**缺少完整核心文献策略在共享UL-only动作范围内的忠实迁移**；FDRS学习策略/注入动作及Joint完整CG/CMA-PPO动作不能用状态组件替代。NA/LB原文传统对照也是gateway offset，尚未开放该动作给任何比较方。可选C-FAST、DecAge及后续RL/创新不额外算当前阻塞。

下一步仍在阶段5：先落实有来源的传统核心策略控制映射；若开放gateway动作，必须先统一所有比较方权限并独立验证adapter；若使用矩阵/AoS状态消融，明确为机制适配且不能冒充faithful原算法。当前没有擅自扩大控制空间或训练。**G5=false，G6未开始；不具备阶段6进入条件。**

## 10. 当前阶段5核心策略推进与忠实性再验收

主攻FDRS，不平摊两篇。原PDF的新核读证据确认§IV.A.2继承原QMIX结构，Fig2/TableI/Algorithm1给出网络和主要超参数；作者PyMARL只作为QMIX参考，不是FDRS作者代码。两份现存CMA checkpoint确为项目D6校准重训，未混称官方模型；Joint embedded folder.joboptions只是打印配置。检索范围/IEEE与GitHub访问限制单独留证，未验证到作者checkpoint并不等于不存在。

- 完整控制链：PaperFDRS DRQN→真实offset→共同gateway adapter→G4原CQF事件。FIFO/EDF经同一权限入口仍offset0；所有packet/原event日志与前轮接口一致，不复制时延/失败/CQF模型。
- Q保留interpretation_A右移和B左移。1aNB/1link、M8、20byte→1size unit；自己的已分配窗口，非实际CQF未来状态。service列Delta+1、release t+Delta*3840均显式记录来源与环境适配边界。
- 原动作{-1,0,…,6}，−1不注入；非法action显式失交；域内但晚offset真实晚交付，不改优先级、不自动修复，不丢统计分母。网络128/64/128、RMSProp、gamma.99、TD target-max；缺失normalization/replay/clock/reward maturity均登记复现假设。
- 用户允许文献baseline训练：A/B各500episode/499更新/2target同步，1000CQF clock slots/episode（与原iteration steps不声称同义），固定同dataset/seed42；各16held-out运行。config/runtime/logs/initial/best/last及hash均保存；best按训练return且保存score所对应update前模型，部署last。无自己的虚拟队列/Stage6 RL。
- 冻结11场景×FIFO/EDF/FDRS_A/FDRS_B共44公平回放，264布尔技术检查通过。9专项case+A/B窗口/future counterfactual共42检查通过，37新增测试，全套207通过。只读重查G2原输入、G3独立47断言与实现差、G4原106检查及87保护文件/原10源码，G1～G4继续有效。

原核心阻塞已从“无可执行完整控制链”收窄为“**完整控制链的忠实性尚未认证**”：Eq3/Ω队列槽语义无法唯一确定；reward流动作回填及clock/decision训练信用分配未证明同原算法。这些有改变策略含义的可能，不能只贴adapter标签算过G5。归一化/optimizer等普通假设与这两组实质语义风险区分。单流4ms间隔让8列矩阵清空，因此A/B训练相同，竞争反例仍不同，不能借相同训练结果消除歧义。

[STAGE5_BASELINE_FIDELITY](STAGE5_BASELINE_FIDELITY.md)有两篇条件审计、完整Fidelity Matrix、来源/假设、控制权限及闭合方法。当前G5凭证technical=true/core_control_readiness=true，但formal=false/native退出2；没有降低门槛或将conditional paper_reimplementation登记faithful_migrated。作者补充材料/语义澄清，或显式研究设计变更后重新审查，才可能解决；本轮没有作变更。**G5=false；G6未开始；不能进入阶段6。**

## 11. 当前FDRS忠实性语义取证（2026-10-01）

- 先冻结231文件/31,277,565bytes，Python快照以.py.frozen保持惰性；字节不变。保持35算法文件、16训练产物、87G1～G4保护文件及原10源码。
- 核读六页FDRS，重建Fig1/2的4×4静态矩阵。首行A=[0,5,1,3]、B=[1,3,3,0]，无论文下一时刻快照；不能唯一确认作者实现。文字意图B有明确数学依据。
- 已闭合团队标量reward与decision-t折扣定义；多flow每CQF周期多个t，1000iterations不能未经证明当1000cycles。
- 原末checkpoint回放训练数据episode0，terminal奖金+10附于τ≈995.2583而不是T=1000的动作record。其信用重分配不能等同原文即时Eq8；R1/R2/R3五个独立反例揭示return/TD/replay/mixer差异。
- 定向公开检索未取得作者代码/权重或消歧材料；IEEE supplement访问未核实。不是没有公开材料的全称证明。DecAge是同组不同方法，不能替代FDRS勘误。
- G5定义边界：原计划为公平可审计完整policy，并未写唯一作者代码；现有fidelity检查要求语义闭合。保留现有门槛，本轮未作研究设计更改。
- 结论B，标签paper-level conditional reimplementation，author-implementation-unverified；两项剩余阻塞为matrix/queue槽语义和reward/训练clock，不是缺模块。旧权重只作条件实现产物；将来合同改变才先更新测试再重训。
- 新增19语义测试，226项全部通过；正式G5重验退出2及保护状态见最新凭证，G5=false，Stage6禁止。

## 12. G5研究设计决定与版本化验收（当前优先）

原始计划未要求取得官方源码/权重或唯一对应未公开作者实现；后续严格检查要求matrix及reward clock语义闭合。公开冲突不能用更多训练解决。本轮依据用户路线A条件式授权，先保存13项旧规则/凭证/文档快照，再形成G5_ACCEPTANCE_REVISION建议和决定，显式实施G5-PAPER-v2。不回溯宣称旧G5通过，不改保护的原计划。

- 新标准：一个完整、来源可追溯的核心论文级适配控制链，限定标签、登记所有歧义/已知偏差，保留分支和反例；公平内核/trace、因果信息、全生成分母、合法资源、冻结输入/训练产物、全量测试仍为硬门槛。
- 标签：FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)。A/B均保留；不按性能选择解释/权重。R1的terminal +10提前回填是已观察到的source条件差异，不能称即时Eq8一致。
- 严格fidelity审查器及原证据保持不变，仍certified=false；R2/R3仅为非等价反例、不是已训练策略。G5-v2通过不证明原论文性能或奖励时钟稳健性。
- 新配置configs/g5_acceptance_v2.json和g5_paper_baseline_declaration.json；验证器verification/g5_paper_readiness.py。基于冻结last权重重复11场景×4标签共44回放，所有动作/物理事件/状态/指标一致，仅CPU计时排除。JSON中的tuple/list与State字符串按原持久化表示比较，不删除任何结果字段。
- 新增15验收反例覆盖冒称官方、隐藏偏差、删除分支、换clock/权重、组件冒充完整策略、未来信息、删除硬条件等。正式完整结果：artifacts/stage5/G5_tests.txt及G5_review.json。
- 35算法文件、16训练产物、87G1～G4保护文件、原10源码维持字节；历史fidelity材料中的G5=false是旧规则结论，作者认证false仍是当前事实。
- G5-v2若通过则阶段6技术前置满足；当前用户授权仍为不进入阶段6。stage6_allowed=false、stage6_entered=false，G6～G8未开始。

本轮最终验收：241项测试（新增15）全部通过；44固定回放逐字段重复一致；G5-PAPER-v2正式通过。G1～G4保护与原10源码哈希有效。作者fidelity仍false，未重训；阶段6技术前置已具备，但本轮禁止启动且未进入。若凭证哈希失效，以校验结果撤销本摘要。
