# goals.md原首节历史决策归档

2026-10-21目标组织优化时完整迁出。以下为迁出时原文，仅用于历史追溯；当前决策以goals.md及最新后继报告为准。

## 0. 当前结论与下一步

**当前尚无已验证的正向RL/VQ方法主线；长期主动目标明确保持为B层，A层只作为毕业风险底线，不因单个或连续候选失败自动触发目标降级。** 候选R5已针对R4“免费主传输＋可加冗余”的结构问题另立共享服务模型：首次传输与反馈重传共同竞争2-TB无线容量，三分片感知报文只有完整完成并进入有限CQF窗口才计及时。遍历5,440个可达状态和22,172个动作未见容量违规，注册根最大归一化二阶交互为0.020515，证明结构修复和非可加联合价值成立；但一步/两步滚动强规划在六个债务×无线根上均与六机会精确DP同值，DP相对best strong平均差为0，故审定`STOP_STRONG_SHORT_PLANNING_COVERS`，不进入E2。这个结果说明“非可加”是必要条件而非RL准入充分条件；详细解释见`r20_6g_tsn/artifacts/thesis_candida  e_r5_shared_service_e1_v1/INTERPRETATION.md`。

候选R4的无训练E1-A已证明原889倍增长主要来自全子集枚举：等价精确DP在4/8/12流104个状态上动作与目标完全一致；12流当前Python DP虽以P95 345.31微秒通过预定压力门，但业务入口复核表明8台机器人映射的16流DP P95仅554.44微秒，已低于来源更直接的1ms移动机器人传输间隔，125微秒CQF周期不能冒充本候选决策时限。加之当前收益按流可加、精确DP规模很小，R4审定为`STOP_DEPLOYABLE_EXACT_FITS_SOURCED_SCALE`，不进入E1-B。该停止不降低B层目标。详细解释见`r20_6g_tsn/docs/THESIS_CANDIDATE_R4_E1B_ENTRY_REVIEW_20261020.md`。

**项目模型谱系现已收敛：`MODEL_BOUNDARY`＋`EVENT_CONTRACT`＋`thesis_message_service_v1`是唯一规范系统基座，但尚不是已验证的正向RL主线。** R2—R4只保留为外生主路径上的选择性冗余探针，R5只保留为六机会共享服务概念探针；没有给出到规范基座的对象、动作、资源、时间、观测和目标映射时，任何微模型结果不得与论文主线累计。R5另有同机会结果立即进入CQF窗口、未对齐严格边界的语义缺口；现有停止仍适用于其自定义抽象，但不得外推到规范环境。完整审计见`r20_6g_tsn/docs/THESIS_MODEL_LINEAGE_AND_DEFECT_AUDIT_20261020.md`。

**M0模型一致性门已按直接L1路线通过，判定`PASS_M0_DIRECT_L1_CONTRACT`。** 后继主线固定使用规范消息级对象、联合无线动作、共享资源账本、严格CQF边界、完整报文及时完成主终点和同权限因果信息；唯一VQ统一为逐流及时服务合同债务，旧消息释放—CQF投影只作为服务可行性投影。六项最小核对通过；旧冻结源未改，后M0适配层把实际采样、联合分支和规划概率统一到配置来源。M0只关闭模型一致性缺陷，不证明RL价值，也不自动选择或授权E0/E1。完整判定见`r20_6g_tsn/docs/THESIS_M0_MODEL_CONSISTENCY_GATE_20261020.md`。

**新的B层问题候选S已条件通过E0，但无训练E1-A v1因预算未完成而关闭，不能进入E1-B。** 它直接使用M0的L1对象与联合无线动作，研究周期控制流一次失期但尚未超过标准survival time时，如何在下一份新鲜更新、反馈重传、事件流和其他周期流之间分配共同资源。唯一用例、14ms临界根、4个合法L1前缀和9项预检均成立；正式运行仍在第一个根的完整多指标前沿求解中触及900秒墙钟门，记录169,788次转移、完整根0/4，判定`E1A_INCOMPLETE_BUDGET`。因此当前既没有强方法覆盖的负证据，也没有VQ/RL价值的正证据；不得把精确认证器耗时解释为RL计算优势。v1禁止续跑或扩预算，详细结果见`r20_6g_tsn/artifacts/thesis_candidate_s_e1a_v1/REPORT.md`和`INTERPRETATION.md`。

候选S的v2单侧定向证书后台PID 24284已结束，但stdout/stderr均为0字节，协议规定的artifact目录及`progress/results/decision/manifest`全部不存在；目标脚本尚无证据进入正式查询入口，判定`LAUNCH_FAILURE_NO_SCIENTIFIC_RESULT`。它不是预算停止或科学正负结果，本轮不自动重跑；记录见`r20_6g_tsn/artifacts/thesis_candidate_s_e1a_v2_targeted_launch_failure_20261020/REPORT.md`。

候选S随后完成双向哨兵v3，判定`S_OPERATIONAL_CLOSE_INCOMPARABLE_SENTINEL`。精确词典序最优保持恢复A0和事件E1不变，以其他A0增加0.00065610、B1及时数总和减少0.00065358取得每根仅0.00000252个的总完成增益；换算`J_full`约为+0.000036个百分点，属于极小的不受保护流间交换。两策略首动作相同，差异只在反馈后的条件续策；完整运行和原v1精确回放通过。按预注册判据不追加词典序、根、预算或求解器优化，S在投入层面关闭且不进入完整E1-A、E1-B或训练；该决定不外推否定所有survival-time调度。详见`r20_6g_tsn/artifacts/thesis_candidate_s_e1a_v3_two_sided_sentinel/INTERPRETATION.md`。

**候选T“R20配置资源模板下的混合流跨周期控制”已完成E0配置门，判定`CONDITIONAL_PASS_E0_RESOURCE_PROFILE`。** 它不恢复旧MCG-GF-NOMA/CTU/SIC，而在固定总资源和L1端到端合同上，让aNB提前一周期选择下一周期两个窗口的周期新传、含事件新传和反馈恢复lane保护模板；每窗4 lane、每周期8 lane严格守恒，旧TB物理、成功率、期限和CQF均不开放。唯一VQ仍是逐流及时服务合同债务，RL只拟承担延迟生效的跨周期配置。R20依据仅定位为TR 38.760-2 Draft的CG配置/激活研究方向，不冒充最终规范。当前只允许设计一次最小E1价值认证；静态模板、债务阈值或短规划若覆盖即停止，未授权训练。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_T_E0_R20_RESOURCE_PROFILE_20261020.md`。

候选T的首次无训练E1-A激活态筛查已按冻结协议执行，但在120.016秒墙钟门停止，仅完成29,864次精确转移、完整根0/4，判定`E1A_INCOMPLETE_BUDGET`。这不是模板等价、静态覆盖或结构价值的科学证据；实现按225个模板分别积分，未复用15×15模板中的共同后缀，是明确计算低效，但不得用该诊断追认结果或自动加预算重跑。当时T仍是活跃B层候选，后继只能先审查等价后缀缓存的计算预检价值并另立协议，不能训练；这一历史状态已由后续v2正式停止结论取代。详见`r20_6g_tsn/artifacts/thesis_candidate_t_e1a_activation_screen_v1/INTERPRETATION.md`。

候选T的非科学等价后缀缓存预检随后通过，判定`PASS_COMPUTE_PREFLIGHT`：15个覆盖全部首/次窗额度行的代表模板与冻结旧求值器逐分数完全相等；分组路径以2,968次转移完成4根×225模板，四根求值约13.45秒，连同旧算法复核总耗时25.328秒，满足120秒正式上限的至少2倍余量要求。预检没有输出业务值、选择最佳模板或计算静态—oracle差，因此不改变E1科学状态；它只允许另立一次重新绑定的正式后继协议。详见`r20_6g_tsn/artifacts/thesis_candidate_t_e1a_cache_preflight_v1/INTERPRETATION.md`。

正式E1-A v1.1随后完整执行，机器判定`STOP_NO_ROOTWISE_PRIMARY_ADAPTATION_GAP`：四根oracle和优化静态都选择`((4,0,0),(0,0,4))`，主终点差精确为0；225模板在四根仍产生6/6/8/8个不同业务向量，并非完全等价。结果审计同时发现协议把模板作用域固定为两窗口后即空动作，导致100B事件在`EV_FRESH`最多完成62B、在已有31B确认进度的`EV_RETRY`最多达到93B，四根E1完整完成量被结构性固定为0；而实际索引28—31共有4个可在16.5ms截止前完成的窗口。因此机器停止只适用于“两窗口后停发”的注册问题，不能外推关闭候选T的混合流跨周期问题。旧决定不改；若继续必须另立会实质改变判据的新协议，至少覆盖4个合法完成窗口并使用共同强因果续策，先关闭终点可观测性再比较强方法。详见`r20_6g_tsn/artifacts/thesis_candidate_t_e1a_activation_screen_v1_1/INTERPRETATION.md`。

用户授权修正上述建模错误后，时域修复预检和正式E1-A v2均已完成。v2让模板仍只控制索引28—29，索引30—31对全部模板统一执行因果`window_work`续策；事件终点重新可观测，新鲜根E1完成概率0.6561、恢复根0.8748，模板产生9/9/13/13个不同业务向量。尽管如此，四根非因果oracle与优化静态均选择`((0,0,4),(0,1,3))`，所有业务分量和尝试数逐根相同，主终点差精确为0，判定`STOP_NO_ROOTWISE_PRIMARY_ADAPTATION_GAP`。同窗工作守恒回借使这一静态模板已能随重传资格隐式适应；连非因果上界都无配置增量，候选T不进入E1-B、训练或确认。不得事后删除回借、增加根或开放物理参数追正号。详见`r20_6g_tsn/artifacts/thesis_candidate_t_e1a_activation_screen_v2/INTERPRETATION.md`。

第三轮B层E0筛选保留候选U“混合流的重叠CG在线激活”，判定`CONDITIONAL_PASS_E0_OVERLAPPING_CG_ACTIVATION`。它不修改T，而把控制对象改为提前选择与UE/流绑定、可能重叠的未来CG激活向量；快速层仍在已生效机会内工作守恒。多CG独立激活、重叠优先级、6GR动态激活/unused-resource研究方向及周期—事件工业混合流均有独立来源，但激活lead time、动态授权/回收边界和强方法后的业务差仍未知。因此当前只允许另立一次无训练E1结构价值预检：先闭合保守—乐观回收语义和L1映射，再检验优化静态与非因果oracle差，存在差距后才比较C-FAST式滚动配置、迟滞阈值、债务MaxWeight和一至两块scenario MPC。不得通过关闭合理回收、挑冲突图或编造延迟追正号。详见`r20_6g_tsn/docs/THESIS_B_LAYER_E0_SCREEN_ROUND3_20261020.md`。

候选U的无训练E1结构预检已经完成，最终判定`PASS_U_E1_STRUCTURE_PREFLIGHT`。v1和等价动作分组修复v1.1都在完成首根后触及120秒门槛；首根精确表哈希完全一致，排除了计算修复改义，也定位到主要成本来自两个共同续策窗口的完整概率树，而非25个profile本身。经投入复核，v2改用与结构问题相称的全成功正概率见证，不加预算、不改根/profile/动作/终点/回收边界：4根×25 profile×2边界共200条路径全部完成，保守和乐观边界均为4/4根提供完整事件终点见证，且边界动作可区分，用时0.562秒。该通过只关闭动作语法、资源映射、回收上下界和终点可达性，不是业务价值、VQ或RL证据；它当时只授权冻结正式E1-A协议，该步骤现已由下段完成。详见`r20_6g_tsn/artifacts/thesis_candidate_u_e1_structure_preflight_v2/INTERPRETATION.md`。

候选U正式E1-A科学合同已经执行。四根位于索引26：事件新鲜/已有31 B确认进度与临界组差异均可由公开TB/ACK账本区分；索引26—27统一执行共同快速控制，profile只在28—29生效，30—31共同续策。父运行四根完整闭合，状态相关无约束oracle平均每根增加0.04032711个及时报文，但它在恢复根牺牲事件流及一类A0换取B1，机器判`STOP_UNPROTECTED_FLOW_TRADEOFF`。该结果证明无约束总量最优发生流间交换，但原“先优化、后检查保护”顺序没有排除次优受保护profile，故另立下述单次判定修复，而不是覆盖父结果。索引26尚无服务报告，故本阶段始终不评价VQ。详见`r20_6g_tsn/artifacts/thesis_candidate_u_e1a_causal_activation_v1/results.json`。

候选U受保护可行性判定修复已完成，最终`STOP_NO_PROTECTED_CAUSAL_PROFILE`。后继保持父运行四根、25个profile、时域、资源、概率、终点和静态基线完全不变，只改为先构造逐根四业务分量均不低于静态的集合，再在集合内优化。151,782次精确转移和281.437秒内，四根完整表哈希、父无约束选择与父决定全部精确复现；四根受保护集合大小均恰好为1，唯一profile都是静态`(g0/A1,g0/B1)`，故受保护主差精确为0。这关闭了“可能存在次优受保护profile”的假阴性缺口：候选U不进入E1-B、E2、训练或确认，也不得通过改根、改时延、改流量或放宽保护追正号。详见`r20_6g_tsn/artifacts/thesis_candidate_u_e1a_protected_feasibility_v1/INTERPRETATION.md`。

候选V“CB-BSR接入与CG数据服务的跨域资源转换”已完成来源优先E0筛选，判定`CONDITIONAL_PASS_E0_CB_BSR_CG_CQF`。它不重开T/U，而把控制点前移到需求发现：在固定上行预算内配置共享CB-BSR机会与CG/数据服务资源，使动作能够改变碰撞、空闲、接入重试及最终错过CQF门的资源转换损失。3GPP 6GR工作稿明确把CB-BSR碰撞率、BSR成功时延、尝试次数、UL资源开销和系统负载列为评价量，也研究CG支持周期/突发流量和更高资源效率；但资源单位、生效时序、盲检/碰撞曲线及到M0的完整映射尚未闭合。碰撞控制、负载预测和自适应GF分配本身已有强近邻，潜在贡献只能来自CB-BSR—CG—CQF完整报文合同控制及强估计/短规划后的受保护增量。E0当时只授权E1-S及其后的无训练解析上界；这些后继现已完成并由下段最终审定取代，训练和业务仿真始终未授权。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_V_E0_CB_BSR_CG_CQF_20261021.md`。

候选V的E1-S来源与动作闭合复核后判定为`PASS_E1S_PARAMETRIC_CONTRACT_SYMBOLIC_ONLY`。符号E1-A第一阶段证明`q=1/2`在`n=0/1`低根的成功BSR相同、在`n=2`根由0增至`p_det`；来源审计也确认TS 22.104移动操作面板紧急停止用例允许2台或以上独立UE、40至250 byte上行非周期事件，并与周期确定性业务共存，但没有给出同一CB机会内的联合触发概率。随后按整数数据TB容量与首个可用窗口等价类完成了不选物理默认值的Stage1C完整端点见证：4个资源类×3种事件大小×10个准备窗口共120个单元中，17个全成功正分支全部只位于`(d(1),d(2))=(2,1)`；`(3,2)`的容量差被每窗CQF额度吸收，`(2,0)`虽有接入增益却以两份周期消息换两份事件消息，不构成受保护净增益。该唯一结构类对应一个CB选择成本`24<c_cb<=36` PRB-symbol；NR前代默认PUSCH表的2 PRB×14 symbol给出28 PRB-symbol的物理可能性，但不能冒充6GR默认配置。加入M0无线成功率0.9后，最有利100 B单一大小仍要求高争用根权重`p_high>0.9369183201`，100/150/200 B等量混合要求`p_high>0.9500774651`，且检测率低于1只会继续抬高阈值。现有来源不支持同一机会双事件并发超过约94%至95%，因此最终审定为`THEORY_ONLY_EXTREME_HIGH_ROOT_WEIGHT__NO_E1A_EMPIRICAL_PASS`：保留完整端点理论边界，不进入随机业务仿真、E1-B或训练；只有未来独立来源把真实资源、响应和并发分布放入该正区域时才可重开。详见`r20_6g_tsn/artifacts/thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1/INTERPRETATION.md`及其`expected_upper_bound.json`。

第四轮E0已条件保留候选W“早期调度信息驱动的预测性CG预留”，判定`CONDITIONAL_PASS_E0_EARLY_INFO_PROACTIVE_CG__BLOCK_TRUST_AND_RELEASE_CONTRACT`。6GR RAN2工作稿明确支持对尚未进入L2、甚至尚未生成的上行数据报告预计时刻和数据量，并把aNB如何信任预测及性能监控列为待研究；W据此让aNB在事件真正到达前决定未来CG数据机会，正确预留可减少SR/BSR等待和CQF过期，错误预留则可能挤占周期流。该问题保持固定预算、完整消息终点、周期＋事件混合流和唯一合同债务，但E0时尚未冻结报告开销、配置生效、错误预留释放和工业预测误差合同，也可能退化为Bayes概率阈值。E0当时只授权一次E1-S；该步骤及后继代数/来源审计现已完成，当前状态以下两段为准。多aNB负载均衡、multi-TRP复制和HARQ—L2 ARQ紧耦合因范围扩张或强规划覆盖风险未获本轮优先准入。详见`r20_6g_tsn/docs/THESIS_B_LAYER_E0_SCREEN_ROUND4_20261021.md`。

候选W的E1-S已完成，判定`PASS_E1S_PARAMETRIC_CAUSAL_CONTRACT__BLOCK_INDUSTRIAL_PREDICTION_CALIBRATION`。对象固定为数据生成前公开的`EarlyInfo`，慢动作只配置未来窗口的业务类CG预留profile，所有预留与报告/配置开销进入固定资源账本，实际TB、ACK、严格CQF、完整报文终点和唯一合同债务保持M0不变；错误预留必须区分`hard_hold`与有依据的因果释放，不能默认零时延回流。来源足以支持未来时刻/数据量报告和工业机器人活动模式，却没有报文级提前量、误差核或可信度校准，也不能把非周期紧急停止写成可准确预测。代数上，单预测单窗口必然退化为`p>(C+K)/(G+C)`的Bayes阈值，因此它本身没有RL职责；只有多预测、多窗口、相关误差、配置延迟和债务耦合在强匹配/短belief MPC后仍有损失，W才可能继续。E1-S当时只授权无训练的完整端点必要条件与参数相图；该步骤现已由下方相图完成，业务仿真和训练仍未授权。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_W_E1S_SOURCE_ACTION_CAUSAL_CLOSURE_20261021.md`。

候选W的无训练代数第一阶段进一步判定为`PASS_STAGE1_CONTROL_VALUE_CONDITIONS__NO_RL_GAP_YET`。单预测最优策略严格是校准概率阈值；多预测、多窗口在给定动作前边际可加时仍是背包、加权匹配或时间扩展网络流，扩大UE/窗口/profile数不自动产生RL职责。完整端点价值必须同时跨过TB机会、报文完成、CQF和逐流保护四个断点；学习职责还要求有来源支持的校准漂移、延迟反馈和可执行再决策，并在Bayes阈值、匹配/流、债务MaxWeight及短belief MPC之后留下稳定损失。该阶段提出的来源检索和无单点相图均已完成，最终状态以下方相图审定为准。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_W_E1A_STAGE1_ALGEBRAIC_SCREEN_20261021.md`。

候选W的有限来源审计判定为`NO_DIRECT_INDUSTRIAL_EARLYINFO_TRACE__MODEL_BASED_PHASE_DIAGRAM_REMAINS_ADMISSIBLE`。3GPP最新工作组进展增强了burst information reporting将进入规范阶段的机制依据；但本轮核查到的工业机器人PCAP、EnAS工厂状态、受限TurtleBot5G和通用用户流量预测数据均不同时具备工业报文级预测发出时刻、预测内容、实际到达、明确许可及合适时间尺度。该结果关闭真实预测准确率单点认证，不按数据缺失自动否决标准驱动模型研究。它当时只允许不选单点的两层相图；该相图现已完成，当前结论以下段为准。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_W_PREDICTION_EVIDENCE_AUDIT_20261021.md`。

候选W的两层完整端点相图已完成，判定`PASS_ENDPOINT_CONTROL_VALUE__STOP_SINGLE_PREDICTION_RL_CLAIM`。3种事件大小×11个预测首窗×10个反应延迟共330个等价类中193个`G>0`，只证明控制杠杆非空而非真实发生比例；从最早索引21出发，100/150/200 B首次正增益分别要求非预测路径晚4/2/1个窗，且首次`G`仅为0.0000656100/0.0000059049/0.0016740392。更大增益需要更长、但来源未闭合的配置等待。固定4 lane与严格逐流保护下，可准入预留必须来自保护余量，故`C=0`；争用lane在预测兑现分支已经造成零和交换，不能靠只回收false分支准入，所以hard-hold与causal-release不改变保护区。正区化为`p>K/G`且要求`K<G`；`K=0`时是支配动作，`K>0`时仍由解析阈值覆盖。W保留为完整端点机制结果，不进入E1-B、随机业务仿真或训练；只有独立来源给出非可加多预测反馈结构和可校准量级时才可另立协议重开。详见`r20_6g_tsn/artifacts/thesis_candidate_w_e1a_stage1b_endpoint_phase_v1/INTERPRETATION.md`。

第五轮E0条件保留候选X“EarlyInfo可信度监控与预测机制切换”，判定`CONDITIONAL_PASS_E0_ACTIVE_TRUST_MONITORING__BLOCK_ACTION_DEPENDENT_OBSERVATION`。它不把W扩成更多预测，而把W解析阈值作为内层强规则，研究aNB在预测可靠性未知/变化时何时启用EarlyInfo、配置性能监控并回退非预测机制。6GR工作稿明确把网络如何信任UL traffic prediction、是否需要performance monitoring以及功能激活/回退列为研究内容，因此动作不是为RL杜撰；但监控标签、成本、反馈时延和可靠性动态均未闭合。E0当时只允许一次E1-S信息结构闭合；该步骤已完成，当前状态以下段为准。详见`r20_6g_tsn/docs/THESIS_B_LAYER_E0_SCREEN_ROUND5_20261021.md`。

候选X的E1-S已形成选择性标签合同，判定`PASS_E1S_SELECTIVE_LABEL_CONTRACT__BLOCK_COST_AND_RELIABILITY_DYNAMICS`。启用受控EarlyInfo时，aNB在数据生成前保存真实上报的时刻/大小预测，expiry后与实际到达配对得到校准标签；fallback时仍观察实际业务，但不得事后生成UE未上报的反事实预测。因此启停动作确实改变未来信任信息，而不是单纯改变当前服务。该闭合来自EarlyInfo可控报告、信任/监控FFS及激活/回退语义的最小研究抽象，不代表规范已经给出字段或成本。报告/监控成本、启停时延和可靠性动态继续保持符号未知；若fallback仍能免费保存同等预测，X立即退化为被动校准＋W阈值并停止。E1-S当时只授权一次无训练两期信息价值解析；该步骤已经完成，当前状态以下段审定为准。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_X_E1S_SELECTIVE_LABEL_CONTRACT_20261021.md`。

候选X的二期信息价值解析已经完成，最终人工审定为`PASS_STRICT_INFORMATION_VALUE__STOP_EXACT_BAYES_INDEX_COVERS`。5,184个无权重有理网格单元中，父摘要得到170个信息翻转，但其中96个处于即时`m=K/G`平局；追加不改模型/网格的保守筛查后，仍有74个`m<K/G`严格翻转和7个全部坐标位于预注册`[0.2,0.8]`区间的严格内部见证。代表见证`theta_L/theta_H=0.2/0.8, pi=0.3, K/G=0.4, beta=0.5`下，即时值为-0.02，而标签的未来选项值使两期总值为+0.014，证明选择性标签确实可以改变当前动作；这些数值只是解析见证，不是工业参数。与此同时，全部动作由闭式精确Bayes指标覆盖，VQ若只改变`G`或`K/G`也只是移动该指标，尚无RL残差。X不进入环境、随机业务、E1-B或训练；只有独立来源闭合可靠性动态、监控/切换成本、耦合规模与在线约束时才可重开，并仍须先比较bandit、信息指数和belief MPC。详见`r20_6g_tsn/artifacts/thesis_candidate_x_e1a_two_epoch_information_value_v1/INTERPRETATION.md`。

X停止后的B层候选组合复核优先保留候选Y“服务感知网络能量状态切换与睡眠机会调度”，判定`CONDITIONAL_PASS_E0_SERVICE_AWARE_ENERGY_STATE__BLOCK_PHYSICAL_ENERGY_TRANSITION_CONTRACT`。6GR与6G系统工作稿明确研究连接态网络睡眠机会、低功耗有限能力/高能力模式、按时域聚合业务及在满足服务要求下动态节能；深度睡眠可能增加时延和抖动，固定负载—能量状态映射也被列为现有缺口。Y把主要维度预先固定为“逐流及时服务合同不退化时降低网络能量”，从而区别于T/U固定资源内的零和再分配；但E0时模式功耗、服务能力、唤醒时延和切换能耗仍未知，周期TSN日历也可能被静态睡眠表、迟滞阈值、VQ-DPP或短MPC覆盖。E0当时只允许一次E1-S来源—动作—能量—服务合同闭合；该步骤现已完成，当前状态以下段为准。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_Y_E0_SERVICE_AWARE_ENERGY_STATE_20261021.md`。

候选Y的E1-S已完成，判定`PASS_E1S_SOURCE_BOUND_MICROSLEEP_CONTRACT__NO_VALUE_OR_RL_CLAIM`。登记的TR 38.760-1 V0.5.0为四组基站参考配置给出micro-sleep与active UL相对功耗，所有组均满足`P_micro<P_active_ul`；轻/深睡眠的最短切换时间分别为6 ms/50 ms，与单aNB、每1 ms都有周期消息且相对期限1 ms的M0合同不相容，故不作为当前动作。RAN3的AI/ML小区激活/停用属于区域/多aNB研究，也不得越过`MODEL_BOUNDARY`的单aNB边界。唯一保留动作是提前选择未来注册上行机会处于micro-sleep或active UL，活动机会内部4 lane、TB、成功率、反馈和CQF全部不变；只比较共同背景相消后的受控无线单元相对能量。微睡眠提前量和未单列的切换开销保持参数化，当前只授权一次无训练Stage1解析必要条件/相图，先检验完整合同是否迫使全部机会活动，以及优化静态、紧迫度/迟滞、VQ-DPP和短MPC是否覆盖。详见`r20_6g_tsn/docs/THESIS_CANDIDATE_Y_E1S_POWER_ACTION_SERVICE_CLOSURE_20261021.md`。

候选Y的Stage1解析必要条件已完成，最终判定`STOP_Y_CERTIFIED_VALUE_COVERED_BY_ACK_RULE`。逐流完整端点证明表明，4 ms静态活动表若删除任一机会，周期流至少损失0.06561或0.081的正概率交付见证，故优化静态表必须8机会全活动；但`L=0`时首机会ACK在第二机会决策前564 tick公开，不含VQ/RL的`ACK_GATED_EMPTY_WORK_SLEEP`可在没有任何周期、事件或重传合法动作时安全睡眠。事件空闲周期骨架每4 ms期望可睡2.9322个机会，但这只是解析上界而非混合流均值；`L>=1`又无法利用相邻ACK。8组RAN1数值仅是相对功耗，零转换开销下的局部降幅为5.0555%至19.2426%，不得写成绝对焦耳。首次v1因误标绝对能量单位并把0.99无线成功率冒充四消息完整端点而作废，v1.1用CQF约束下的严格正概率见证修正且停止结论不变。Y不进入E1-B、环境或训练；详见`r20_6g_tsn/artifacts/thesis_candidate_y_stage1_analytic_v1_1/INTERPRETATION.md`。

候选R3已按“长期契约＋未知/变化动态＋窗口感知冗余”路线完成E0—E1：持续四流模型严格可行，长期VQ在预注册容差口径下相对无VQ注册规则恢复可行，短规划也显著降低VQ-DPP资源；但简单EWMA＋VQ短规划与知道模型的Bayes参照逐流结果近同且少用0.2476%资源，故未知动态没有留下受保护的RL职责，最终`STOP_SIMPLE_ADAPTATION_COVERS`，不进入E2。R3初版预算8/9严格不可行、预算10才可行的设置错误，以及固定编号tie-break饿死同构流、有限tape加容差造成公平规则假可行的审计均已留痕；32个注册公平静态策略精确期望下0个严格可行，临时`STOP_VQ_ROLE`已撤销。详细解释见`r20_6g_tsn/artifacts/thesis_candidate_r3_e0_e1_long_running_v1_1/INTERPRETATION.md`。

此前候选R2的最小E1证明了“有限冗余预算＋混合合同＋TSN窗口”在冻结小模型中存在非平凡控制空间，但没有通过VQ/RL价值门：中心精确CMDP可行，无VQ阈值仅差0.1644个百分点，VQ-DPP和短VQ-MPC的共同合同缺口反而为2.5134和1.7073个百分点；无记忆消融不改变精确最优，不能建立RL所需的持续状态价值。R2不进入E2，也不通过追加V值、规划时域或参数扫描追正号。候选A的完整E1反事实认证只发现单环境、低量级局部残差；候选G的BAT窗口价值探针未发现受保护的信息价值；候选R则在E1-A数据准入阶段因指定数据需要IEEE DataPort登录/订阅、实际CSV与数据许可无法核查而停止。A、G、R、R2、R3、R4、R5均不进入E2；合同感知联合恢复、此前批量机会、低开销BC/RL/VQ及所有旧分支继续停止，确认数据保持封存。

R2的自动判定码为`STOP_RL_ROUTE_STRONG_CONTROL_COVERS`，但该字符串不能按字面引用：中心冻结强基线实际是不可行，并非已经覆盖精确最优。保留原机器输出，人工审定结论是**问题层价值有限成立、窗口机制有条件性信号，但VQ最低职责失败且RL必要性未闭合**。详细证据见`r20_6g_tsn/artifacts/thesis_candidate_r2_e1_model_value_v1_1/INTERPRETATION.md`。

**方向决定：保留固定题目“VQ引导RL”，但不再把当前消息服务实例当作默认正向研究主线。** 现有模型在其声明范围内具有可信事件、资源、因果和评价账本，可继续作为实现资产、强基线来源及失败边界证据；它没有证明自己包含强规则之后仍有足够大、稳定、公开可辨认且适合学习的剩余损失。后继应从有独立业务依据的新控制问题重新建模，而不是给当前实例追加扰动、状态量、网络或训练轮数。

第二轮E0曾保留候选G：**已注册混合流的实际到达时序在已声明TSCAI范围内变化时，强控制是否留下可重复、公开可辨认且简单自适应规划未覆盖的跨域损失。** 随后的冻结E1在`train/4100—4107`把32ms后的96份周期消息统一后移一个CQF周期。知道真实BAT的同构规划相对名义规划净增益为`0/1583=0pp`并造成周期流退化；相对强C0少10条及时消息（`-0.631712pp`），仅1/8环境改善。因此按协议停止，不执行近期估计/区间鲁棒第二阶段，不用更宽窗口、反向偏移或学习器追正号。详细证据见`r20_6g_tsn/artifacts/thesis_candidate_g_e1_bat_window_v1/REPORT.md`。

问题先行的新模型E0筛选已完成。configured-grant配置适应和无线抖动下TAS偏移均因强近邻或简单方法覆盖风险在E0停止；候选R曾因真实业务、标准动作和双路径逐包数据说明而条件保留，但现已执行E1-A并在来源准入处停止。作者采集脚本支持同一序号、同一发送时刻的双接口设计，然而官方数据文件需要登录/订阅，代码仓库不含数据且未声明许可证；因此不能用论文描述替代实际字段、同步、缺失和因果时序审计，也未运行时间结构统计。该结果是**证据不可准入**，不是“双路径历史无价值”的科学否定。详细结果见`r20_6g_tsn/artifacts/thesis_candidate_r_e1a_data_admission_v1/REPORT.md`。

当前B层主线按以下顺序推进：

**当前主线已经纠正为Joint Flow已发表基准的协议迁移研究，而不是继续寻找第二个相似真实场景。** 已发表、可引用且可复现的模型场景本身可满足模型研究的业务来源资格；真实trace或真实部署联合校准只在声称真实分布/部署外部有效性时成为硬要求。不能把“未取得第二份真实场景”当作否决Joint Flow派生研究的理由，也不能反过来把论文发表等同于其中所有参数均为实测或标准默认值。

1. **主线候选`JF-R20-VQ`已经完成E0继承—替换—新增合同，判定`PASS_E0_PUBLISHED_BENCHMARK_MIGRATION__BLOCK_R20_CONTROL_LEVER_CLOSURE`。** 继承Joint Flow的10,000/50,000设备、Beta/Poisson非周期聚合到达、三类时敏事件流和无线—TSN/CQF架构；原MCG-GF-NOMA、CTU/SIC、GB及CMA-PPO完整保留为遗留复现/对照臂，不改名冒充Rel-20。新主线另行重建面向Rel-20/6GR研究方向的CB需求发现、configured/dynamic grant和数据服务资源配置抽象，增加周期确定性流形成周期＋事件混合流，并保留M0的完整报文—ACK—严格CQF—逐流合同终点。唯一VQ是逐类及时服务合同债务，RL只候选承担有配置提前量的慢时标资源配置。详见`r20_6g_tsn/docs/THESIS_JOINT_FLOW_R20_VQ_MAINLINE_E0_20261021.md`。
2. **无训练E1-S迁移闭环已完成，判定`PASS_E1S_SYMBOLIC_DUAL_LEVER__BLOCK_R20_RESOURCE_AND_TIMING_CALIBRATION`。** 原`碰撞/单例/空闲/GB恢复`已映射为新`CB碰撞/成功BSR/空闲/数据及恢复服务`，CB、数据和恢复进入同一固定PRB-symbol账本；低事件根中增加CB选择不增加单例发现且可能挤占完整数据服务，高竞争根中`q=1`全碰撞而`q>1`可产生正单例发现，构成配置过量与不足的双侧符号见证。业务成功仍必须穿过数据TB—ACK—完整重组—严格CQF。该通过只证明可证伪结构，不证明实际R20资源/时序落入正区。详见`r20_6g_tsn/docs/THESIS_JOINT_FLOW_R20_VQ_E1S_MIGRATION_CLOSURE_20261021.md`。
3. **参数版本递回与等价表已经闭合，判定`PARAMETER_PRECEDENCE_CLOSED__BLOCK_CB_NUMERIC_CALIBRATION`。** 统一规则为R20优先，R20只给机制/FFS时依次采用R19、R18、R17、R16最新适用规范；各版本均未涉及的业务、TSN或研究设定保留Joint Flow/M0来源，不能把沉默当废止。主配置采用R20的4 GHz、TDD、30 kHz、20 MHz及竞争式CB-PUSCH/CG方向；R20还给出竞争式PUSCH采用典型Msg3的1或2 PRB、QPSK评价假设。30 kHz时隙、CG Type 1/2、MCS/TBS及进入既有CG/HARQ过程后的计时语义由当前可核查的Rel-19 TS补齐，但R19 timer不替R20未定的CB响应/重试填值。R16—R19中常见的`CB-PUSCH=codebook-based PUSCH`与本处`contention-based PUSCH`不是同一对象，禁止同缩写递回。Joint Flow人口/到达/期限和CQF保留；CB持续符号数/选择数、检测、配置/响应时延、事件字节数及CQF服务额度继续保持相图坐标。详见`r20_6g_tsn/docs/THESIS_JF_R20_VQ_PARAMETER_PRECEDENCE_20261021.md`及`r20_6g_tsn/configs/jf_r20_vq_parameter_precedence_v1.json`。
4. **无训练E1-A父协议v1从未执行，并已由适配闭合v1.1取代。** 复核发现v1以`q·c_cb`混合计量时频CB单元与DMRS/签名选择，会错误增加PRB-symbol成本；同时125 μs只可保留为Joint Flow/M0 TSN基准，不能继续继承原60 kHz、7符号TTI的对齐解释。v1.1把动作拆为时频单元`g`和签名模式`s`，资源只按`g·c_cb`计费；统一30720 tick/ms时间、显式CB→响应→数据→ACK→逐hop CQF链，以payload坐标同时导出无线TB数和TSN帧开销，并消除M0 quota=2与Joint Flow Qsize=3对同一服务容量的叠加。当前只允许Stage A保守共享签名与乐观无碰撞签名上下界；Stage B和RL继续关闭。详见`r20_6g_tsn/docs/THESIS_JF_R20_VQ_E1A_ADAPTER_CLOSURE_PROTOCOL_V1_1_20261021.md`及`r20_6g_tsn/configs/jf_r20_vq_adapter_contract_v1_1.json`。
5. **Stage A的资源、时序、边界逻辑与跨周期语义已经闭合，但精确有限状态求值路线现已被目标盲规模证据停止，正式业务价值仍未计算。** v1.1—v1.3保留的2,062个`g`感知非支配装箱类、精确单例分布、共同服务合同和静态/oracle信息权限继续有效；停止原因不是这些语义错误，而是完整概率分布的状态物化不可承受。下一方法必须共享同一套服务内核和业务端点，只改变求值器为配对Monte Carlo及置信区间，不能因此删减碰撞重试、期限年龄或CQF。详见`r20_6g_tsn/docs/THESIS_JF_R20_VQ_E1A_BOUND_LOGIC_AMENDMENT_V1_2_20261021.md`、`r20_6g_tsn/docs/THESIS_JF_R20_VQ_STAGEA_CROSS_PERIOD_CONTRACT_V1_3_20261021.md`及`r20_6g_tsn/docs/THESIS_JF_R20_VQ_STAGEA_SPARSE_SCALE_PREFLIGHT_V1_4_20261021.md`。
6. **30 kHz继续作为正式主配置，60 kHz不作为追求正结果的替换项。** 30 kHz slot为15360 ticks，恰含4个3840-tick CQF周期，所有slot边界与CQF边界重合；两个数据窗的网关入口余数为992/2640 ticks，1/2/5 ms期限各有3个CQF相位等价类，故无线slot与CQF周期不相等不会使模型失效，但正式比较必须分相位或按冻结权重聚合。Joint Flow的125 μs对齐来自60 kHz＋7符号，当前TB为2符号；改60 kHz需重建完整资源/时序合同，只能作为后续预注册对照。详见`r20_6g_tsn/docs/THESIS_JF_R20_VQ_30KHZ_CQF_ALIGNMENT_AUDIT_20261021.md`。
7. **v1.5.1已完成报文级公共服务核、缩小跨周期核对、因果运行时和动作菜单规模预检，但正式业务E1仍未解锁。** v1.5的键控随机核在28个`n=0..6,g=1..4`占用单元与逐标签穷举最大误差为0；v1.5.1进一步实现同一消息身份的CB重试、P/E/R数据权限、反馈后第二次TB尝试、全分片重组及逐链路CQF容量。两事件单周期分布`{0:0.78125,1:0.1875,2:0.03125}`与独立解析误差为0；单事件两周期接入重试加数据恢复分布`{0:0.4375,1:0.5625}`与独立解析误差也为0。因果接口不暴露未上报当期事件数或未来随机带，并与固定轨迹在非零CQF相位下对齐。CQF主语义明确为外部网关严格下一边界入队、内部无阻塞时每跳一周期管线。每个固定响应/配置时延坐标下，2,062个装箱代表与完整P/E/R配额形成1,186,417个动作效果类，四相位日历约10^24种，证明全局穷举静态日历不是可信默认。下一步只允许冻结静态搜索的算法/重启/预算/挑战者审计与因果规划的时域/终值/动作提案/单决策预算，之后才可做开发集运行时/方差预检。当前仍为0业务目标、0控制器、0优化器、0训练、0确认访问；正式评估、Stage B和RL仍关闭。详见`r20_6g_tsn/docs/THESIS_JF_R20_VQ_STAGEA_MESSAGE_KERNEL_V1_5_1_20261021.md`及`r20_6g_tsn/artifacts/jf_r20_vq_stagea_message_kernel_v1_5_1/REPORT.md`。
动作规模的1,186,417是保留精确CB结束tick的保守上层菜单，不应写成已证明不可再压缩的最小菜单。当响应/配置时延坐标固定后，可按首个可服务数据窗进一步等价压缩；`1000 ticks`纯技术示例为158,100个动作，但四相位日历仍约`6.25×10^20`，故“不可默认穷举全局最优”的决策不变。

8. **候选Z的停止结论保持，但范围被纠正。** `STOP_Z_NO_SOURCED_MASS_CONCURRENT_ACCESS_TIMESCALE`只否决“用新找到的流程工业真实业务认证大规模短时CB竞争”的主张，不否决Joint Flow已发表基准或标准化压力模型作为明确标注的模型研究场景。Z后的“来源约束区间/包络”仍可作为外部有效性与敏感性扩展，不再阻断当前基准迁移主线。
9. **协议迁移不能简化为版本号替换。** R20场景判断保持：M0只是Rel-20/6GR迁移框架中的configured-grant子集，工作稿还研究dynamic grant和共享CB-PUSCH，但不是最终6G冻结规范。原动作`(N_CTU,N_s,N_r,N_GB)`仅属于遗留臂；新无线动作、成功/碰撞语义、配置时序及资源开销必须重建并披露为研究抽象。
10. **以B层贡献而非A层补缺选择投入。** B层潜在核心贡献不是“R16改R20＋PPO输入VQ”，而是形成一个资源、时序和端到端合同闭环的协议迁移控制问题，并证明VQ引导联合方法在逐类合同、尾部业务、资源效率、适应或在线成本中的至少一个主要维度获得稳定支持。A层仍只作为毕业风险底线。
11. **历史候选和旧停止不改判。** U及T/V/W/X/Y等注册实例不重开、不通过调参数追正号；它们提供的资源守恒、完整端点、逐流保护和强方法覆盖经验作为新主线的前置约束，而不是与新主线累计正向结果。

新增执行纪律：长期合同模型在方法比较前必须用严格主终点做可行性预检；同构流基线必须显式检查轮转公平与逐流饥饿；有限样本结果若靠近容差且与解析/精确下界矛盾，先做精确期望核对。以上是可信度要求，不是新增多层审计流程；只在矛盾实际出现时触发。

题目及三要素已决定保留；这不构成任何具体RL/VQ设计必然有效的预设。若有依据的新控制问题仍无法通过准入，应在固定题目内讨论核心贡献范围和完成路径，而不是擅自改题，也不能为了兑现题目词语继续制造新机制、放宽证据标准或追加训练。


