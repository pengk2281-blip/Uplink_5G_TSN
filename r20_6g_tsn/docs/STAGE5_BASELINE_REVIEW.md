# 阶段5：Baseline审查、共享接口与复现边界

更新：2026-10-01（规则修订轮）。当前采用[明确修订记录](G5_ACCEPTANCE_REVISION.md)中的G5-PAPER-v2，按论文级条件适配baseline准备标准重新验收；作者fidelity仍未认证。最新正式结论以artifacts/stage5/G5_review.json和stage_status绑定哈希为准。本轮不进入阶段6。

> 下文第1–6节保留第一轮非学习迁移记录（170测试）。本轮允许仅为文献复现训练；当前完整控制链与忠实性结论见第7节，旧“未训练/只有组件”不作为最新状态。

## 1. 实际起点与正式范围

进入时读取执行索引、进度、八阶段计划、G2/G3/G4凭证、独立报告、study_profile及阶段4源码；核查 reproduction、extensions/legacy_5g 和文献复现记录。确认G1/G2/G3/G4有效、116测试及原10源码登记有效。G4绑定了现有内核和旧测试；本轮逐项保存87个受保护文件哈希，新增调度适配层，不修改它们。

既定阶段5要求：保留原5G入口/结果；统一固定服务、EDF/期限与AoS参考；矩阵特征不能冒充完整FDRS；Joint Flow去除CTU/GF/GB后不能冒充原协议；C-FAST可选；配置、轨迹、信息时点、资源、失败和尾包口径一致。本轮用户额外要求至少一个完整核心文献baseline成功迁移，验收不能仅靠FIFO/EDF加两个原文组件。

范围：非学习确定性策略、统一UL选择接口、同trace小案例、算法来源审计及组件一致性。没有加载权重、训练、RL环境/奖励重设计、虚拟队列创新或长随机实验。

## 2. baseline盘点（19个方法/框架家族，非19个可运行策略）

计数不重复CG参数版本、图表、57个工具脚本；PPO为CMA-PPO的优化部件，当前未发现独立普通PPO基线。完整机器清单 `baselines/inventory.json`。

| Baseline | 来源与原场景 | faithful部分 | R20适配/省略 | 算法是否变化、状态/验证 |
|---|---|---|---|---|
| GB-enhanced MCG-GF-NOMA | Joint Flow；原CTU/GF/GB/NOMA | 原 `GBEnhancedMCGGFNOMA` 保留 | 不导入原空口 | 直接替换空口会改变协议；未迁移 |
| MCG-GF-NOMA（无GB） | 同上 | `MCGGFNOMANoGB` 保留 | 同上 | 未迁移 |
| SCG-GF-NOMA（有GB） | 同上 | `SCGGFNOMAWithGB` 保留 | 同上 | 未迁移 |
| SCG-GF-NOMA（无GB） | 同上 | `SCGGFNOMA` 保留 | 同上 | 未迁移 |
| AoS-enhanced CQF | Joint Flow Eq.(12)-(13)/Algorithm3 | 独立移植hop-only准入布尔判据 | integer ticks、实际gateway处只读诊断 | **组件非完整baseline**；32个原函数对照输入一致 |
| Standard CQF | Joint Flow/原 `StandardCQFScheduler` | 原入口保留；G4已有CQF服务 | G4共用环境 | CQF服务不算另一个UL策略 |
| CMA-PPO | Joint Flow/原 `CMAPPOAgent` | 原代码/两份现存checkpoint保留 | 动作/信息接口规划，未载入权重 | CTU/CG动作需重定义，阶段6候选 |
| CMA-DDQN | Joint Flow/原 `MultiAgentDDQN` | 原学习对照保留 | 同上 | 不训练；不可称已R20复现 |
| FDRS | GLOBECOM2024 GF-CQF、多BS/多跳 | Eq.(3)矩阵维度、长度增量、印刷更新 | 单独显式语义窗口更新；无DRQN/QMIX | **不提供伪队列排序**，完整策略不可执行 |
| NA（Naive） | FDRS原文传统对照 | decoded flow，offset=0定义 | 尚缺共享gateway控制接口 | 原控制量不是UL选择，未迁移 |
| RA（Random） | FDRS原文传统对照 | 从原offset动作空间随机选择 | 同上，且本轮不随机采样 | 未迁移 |
| LB（Load Balancing） | FDRS原文传统对照 | 选择矩阵标准差最小offset | 原文不足以直接给出UL排序 | 未迁移，不能改名为UL负载排序 |
| C-FAST | 已登记CG周期协调论文 | 既定计划可选参考 | 当前接口不控制CG日历配置 | 未实现；可选不额外阻塞 |
| DecAge | 已登记近邻论文/旧创新评估 | 只盘点来源与控制空间 | 不接入虚拟CQF/约束学习 | 非本轮已选必迁项 |
| FIFO | sanity，阶段4固定先到先服务 | generation_tick、packet_id排序 | immutable候选→共享whole-TB准入 | 完整策略可运行；与G4包状态/指标一致 |
| EDF | sanity/既定期限感知项 | deadline_tick、generation_tick、packet_id | 同一适配层，不给retry额外奖励 | 完整策略可运行；优先级/冲突测试通过 |
| ABP | 项目后续周期机制扩展 | 原研究入口保留 | 未迁移 | 非干净文献baseline，排除 |
| DBP | 同上 | 同上 | 同上 | 排除 |
| f-EDF | 同上 | 同上 | 同上 | 排除 |

原论文复现类：4无线框架+2TSN方法；学习类CMA-PPO/CMA-DDQN另列。核心FDRS本身也是学习方法；其传统对照NA/RA/LB已识别，但动作是gateway注入offset。不能因为名称看起来像传统排序就实现另一种算法。原R16完整训练曲线未本轮重跑；源码/既有入口、数据及权重未改，原组件一致性验证与完整图表复现严格分开。

## 3. 来源与新增FDRS原文歧义

两篇原PDF全文分别6/16页重新提取；关键公式页渲染后核读。13条来源哈希在新增 `baselines/source_manifest.json`，关联既有 `PAPER_FDRS/PAPER_JOINT_FLOW/PAPER_CFAST/PAPER_DECAGE`。保留canonical source_registry和SOURCE_REGISTER字节，避免使既有G1～G4失效。PDF哈希、全文、公式页和locator位于 `artifacts/stage5/source_review/`。DOI入口本轮未成功取得正文，事实依据为本地原PDF，不声称在线已验证。

### FDRS矩阵不是优先级规则

原矩阵 `Q^n_tau ∈ R_+^(|E|×M)`，行=TSN链路，列=未来 `tau+m` 的资源块，元素=sum(flow.size)，不是默认包数或bytes。单流当前组件样本 `M=1ms/125us=8`。代码只实现原样本整数abstract size units；不将20byte或84bytewire偷偷映射为论文size=1/2。

更新贡献只来自当前已观测decoded flow的已分配资源块；`reserve_observed`要求调用者明确给出 `(link,column)`，不会擅自推导decode→注入→首链路的对齐。没有输入实际CQF未来状态或未来无线结果；矩阵未送给FIFO/EDF。原文局部Q由BS自身分配维护；全局求和不是授权每个BS读取全局未来。

原PDF p.3/printed1799 Eq.(3)明确印刷为 `Q_(tau-1) T`，`T=[[0,I],[0,0]]`。row `[1,2,3]`右乘结果是 `[0,1,2]`；正文 `tau+m` 时窗推进应为 `[2,3,0]`。当前提供 `literal_equation_3` 与 `semantic_tau_plus_m_adapter` 两个显式选项，后者是解释适配，不能写成印刷公式本身。另有Algorithm1 `terminated=False`后`while not done and terminated`、TableI期限/.125ms导致非整数M、到达概率表文不一致；完整复现需逐项解释，不能静默修补。

原FDRS策略用DRQN/QMIX选择 `Delta∈{-1,0,...,M-2}`；-1不注入，0直接注入，其余延后注入。没有固定优先级、deadline tie-break或UL retry排序。本地未找到其原策略源码/训练权重。`FDRS.select`明确拒绝执行；专项测试验证矩阵构建/更新/维度/增量/观测/边界，并验证无法凭空执行“FDRS排序”。尚未实现的policy规则不会通过伪测试。

### Joint Flow的AoS与学习部分

Eq.(14)-(16)优化长期按期限成功流数，并有总CTU和TSN队列约束；无线行动为CG中的CTU/start/repetition/GB配置，依赖CMA-PPO，不是单个packet的UL优先级。现有代码有critic global/per-agent、GAE vs literal Eq20、忽略offset动作投影等明确读法差异，不能把默认实现全标faithful。

Eq.(12) `T_pre=hops*Tslot`，Eq.(13) `age+T_pre<=D` 是gateway准入条件，无候选重排规定。独立tick布尔判据与原 `paper_aos_gate_allows` 在32个对齐输入一致。本轮adapter仅在实际gateway入队后只读诊断，未改变CQF或无线环境。

反例：入队26880ticks时，hop-only预测 `26880+3840=30720` 允许；实际严格边界进入下一batch，交付34560ticks，失期。这是原判据乐观范围，非G4漏算；不能将AoS谓词包装成真实端到端保障或任意改成UL EDF规则。

## 4. 统一Scheduler接口与适配方式

`Context`：当前tick/opportunity ID/end/RBs/budget、已准备且合法的候选packet快照、已反馈历史、local queue数量、自己的已授权服务历史。候选只有ID/flow/UE、generation/deadline/ready tick、attempt count和PDU bits，均为不可变dataclass/tuple。反馈success只有FEEDBACK事件后可见；decode结果和实际CQF状态不进入policy。

输出 `Decision(packet_ids, opportunity_id, rb_indices, metadata)`。当前whole-TB容量只容纳1个256bit PDU；至多选择一个packet，完整使用当前12RB。未准备、容量不足、已知乐观路径超期、重叠资源由共享规则屏蔽；非法ID、未来op、额外/部分RB和双选在任何状态或资源修改前拒绝。

`ScheduledSimulator`继承G4 Simulator，**只拦截UL opportunity**：生成只读快照→调用policy→验证→临时限制继承准入handler可遍历的候选→恢复完整packet映射。packet对象不复制，执行直接委托原handler；transmission、decode、outcomes、feedback、准备、转送、CQF、deadline和metrics全部仍属G4。候选容量合法性使用共享ResourceBook副本检查，deadline可达屏蔽使用原G4 published optimistic lower bound；不读取实际CQF或未来outcome。

G4固定FIFO会遍历所有READY包，对未选者留下资源冲突拒绝；Stage5接口只提交被选包，因此policy deferral不会伪造物理失败。非selected仍保留queue及统计分母。FIFO交叉比较覆盖所有packet状态/attempt/事件时刻/交付/失败结果和指标，只有诊断 `last_rejection` 容许此明确差异。

不使用未来信息的保证针对此观察API和两个已审计策略，不宣称在同Python进程中隔离任意恶意插件。UE队列计数由生成、已收到反馈及本地期限结算维护；不从gateway实际交付反推隐藏信息。

## 5. 公平trace及三个验证层级

`scenarios/stage5_deterministic.json`绑定冻结profile SHA和30720ticks/ms；seed=0是身份元数据，无随机采样。每个packet/attempt预生成布尔分支，两策略读取相同输入；未用分支不消费。如此避免按算法实际调用顺序独立抽取信道导致环境不公平。不同packet被调度时对应自己的同一分支，不声称不同排序下decode后的观察必然相同。

11场景：单包、两个UE同资源竞争、不同期限、retry与新包竞争、双失败、容量不足、两业务周期双失败/尾包、CQF边界前/等于/后、CQF buffer溢出。竞争/2ms期限/32byte超限均标diagnostic；不修改20byte/4ms/1ms配置。gateway-only边界案例明确没有模拟无线段，也不伪称policy在该处做选择。

| 验证层 | 当前证据 | 限制 |
|---|---|---|
| Level1算法合法性 | 不存在资源/双占/未准备/未来输入等反例；所有生成包分母；54专项测试 | 两个已审计sanity策略，非完整FDRS |
| Level2复现一致性 | FIFO与G4包状态/指标；AoS原函数32输入；矩阵独立右乘/左移反例 | 未重跑原R16完整学习曲线；不要求R20数值等于R16 |
| Level3统一环境公平性 | 11同trace场景×FIFO/EDF，共22回放；163检查 | 无性能排名、无可靠性Monte Carlo证明 |

核心结果：首传19200ticks=.625ms；retry start20856、entry25680、CQF start26880、delivery30720=1ms；26879entry→30720delivery，26880/26881entry→34560delivery。每op最多一个256bit PDU，二包占不同op。双失败未交付、未授权包、尾包、buffer溢出都在分母。不同期限输入FIFO先a，EDF先b，两者合法。

基础指标延续G4 generated/delivered/on_time/deadline_missed/undelivered、radio_attempts/resource_prb_symbols、失败原因及整数延迟，新增retry次数、CQF溢出、conditional delivered mean/max延迟、UL决策点queue mean/max、候选平均数、decision calls及实际CPU ns。平均值使用有理数；无交付为null。queue mean/max只采UL决策点，不声称时间平均；CPU不进入模拟时钟、不作为速度性能结论。FIFO/EDF选择复杂度O(n)时间/O(1)额外空间，适配层候选枚举及资源检查另计。

## 6. 测试、凭证与本轮G5结论

运行入口：

```
python -m r20_6g_tsn.experiments.run_baselines
python -m r20_6g_tsn.verification.validate_stage5 --write-evidence
```

第一条生成22个完整event/packet/decision回放和comparison，退出0。第二条先后核对进入快照、13来源、G1～G4、原10源码；重跑G4原106检查以及新163检查、全部170项测试（新增54）。正式 `passed=false` 并返回2，区别于技术测试失败。`deterministic_baseline_readiness=true`仅说明接口/FIFO/EDF可用，不等于正式G5。

**真正阻塞：尚无完整核心文献policy在本轮UL-only控制空间内完成faithful迁移。** FDRS缺原DRQN/QMIX策略/权重且决定gateway注入offset；Joint Flow完整CG/CMA-PPO行动与CTU/GF/GB绑定，AoS组件不足以代表整套方法。NA/LB虽然是原文非学习对照，也不能不加说明地换成UL排序。源歧义必须在完整FDRS复现解释中解决，但不造成G2～G4回退。

后续闭合G5需要选定并落实一个有依据的**实际核心文献控制映射**：例如统一开放并审计gateway注入动作后迁移原NA/LB作为文献传统对照（所有比较方共用同一控制权限），或完成来源明确的传统UL调度方法；完整FDRS再单独需要原策略实现/权重和论文歧义处理。若改成既定计划允许的“同无线动作/不同状态表示”参考，必须明确是机制适配而非faithful FDRS，不以此绕过本轮更严格验收。当前没有扩张控制范围、另启学习训练或声明这些工作已完成。

所有本轮运行证据不会覆盖G1～G4凭证。原源码、冻结profile、旧标准/论文登记、G2/G3/G4文件哈希不变；未发现内核需修正的新模型错误。重传0最终余量、buffer无空位、p=.1未校准和理想同步风险保持。**阶段5部分完成；G5未正式通过；不能进入阶段6。**

## 7. 当前核心策略重实现与G5复核

正式详细记录见[STAGE5_BASELINE_FIDELITY](STAGE5_BASELINE_FIDELITY.md)。本轮选择FDRS：原文明确DRQN/QMIX结构及主要训练参数，真实动作是gateway offset，可通过共同入口映射；Joint的CTU/CG/GF/GB原动作与冻结资源不兼容，不以AoS代替。

FDRS A/B两种条件化论文重实现已完整训练、载入本地可追溯last权重、在同一G4内核执行offset控制。所有比较方共享gateway权限；FIFO/EDF经新入口仍复现前轮全部packet/event轨迹。M8、1aNB、20byte业务、integer ticks/CQF/失败/deadline均保留；非官方模型，不声称原论文数值复现。

各500训练episode、16 held-out；固定seed/config/dataset/runtime，499updates及2target同步，initial/best/last哈希保存。44公平回放和42专项检查通过；新增37，全套207测试通过；G1～G4的87保护文件及原10源码不变。Stage6、自有虚拟队列和Joint学习方法未接入。

当前唯一实质门槛仍是核心文献忠实性：Eq3/Ω队列语义、reward结算/clock-step信用分配无法据已取得材料唯一验证。完整可运行不等于faithful认证；G5=false，阶段6禁止。缺官方权重本身已由透明重训处理，不再作为单独阻塞。未调整G5设计或门槛。

## 8. FDRS语义取证轮

最新依据：[忠实性证据包](FDRS_FIDELITY_EVIDENCE.md)、[不可唯一复现说明](FDRS_REPRODUCIBILITY_LIMITATION.md)。冻结231个输入、保持35个算法/adapter/训练文件及16个训练产物；本轮不改policy、不重训。19新增独立测试使测试计数226，全回归结果见正式G5。原文t≠τ、团队奖励、文字左移已明确；作者matrix/槽原点与奖励回填/terminal/iteration计数仍未唯一确定，G5=false。没有新baseline、Stage6或虚拟队列。

## 本轮回归与验收结果

新增19项，226项总测试全部通过；FIFO/EDF既有163检查和核心42检查通过；11公平场景×4标签=44回放通过，未作性能排名。G2完整参数检查、G3独立47断言/实现对照、G4 106检查均通过；87个G1～G4保护文件、原10源码、35算法/adapter/训练文件及16训练产物哈希不变。专门fidelity及G5的native退出码均为2，证据完整性通过而语义认证未通过，Stage6=false。详见G5_review.json、G5_tests.txt与fidelity_semantics/prior_gate_recheck.json。

## 9. 当前路线A：论文级身份与新版G5（优先于旧G5状态）

没有修改FDRS原policy、adapter、配置、训练权重或选择逻辑。当前可运行标签为FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)，分A/B保留。它可以用于同一R20环境的有条件学术比较，但不足以声称原作者完整实现、原文实验结果或未验证clock下的性能结论。

状态/action/reward代数项/network可追溯；reward时钟并非已证明与源即时条件相同，terminal提前回填作为已知偏差单独登记，不能只称缺作者材料。R2/R3非等价反例并不是已训练策略。归一化/回放/episode及target计数/框架默认/队列相位/单aNB等假设由新版声明列出并绑定冻结合同。

旧fidelity=false和旧G5=false保存原字节；新版允许透明登记后的论文级准备状态，不宣称作者忠实性变true。新增声明及正式G5字段是研究设计修订，不是baseline算法优化。公平固定11场景×FIFO/EDF/FDRS_A/FDRS_B共44回放重复核查，除CPU耗时外所有字段一致。

当前不需要换Joint Flow来解决门槛：现有Joint审计未证实更完整官方来源，CG/CTU/NOMA控制无法按现在whole-TB接口忠实直接替换。继续保持组件级，未增加baseline数量。

新增15验收反例，全部回归由新版G5入口执行；35算法/16训练产物/87保护输入及原10源码不变。G5通过意味着可开始下一阶段的技术前置准备完成；本轮仍不启动阶段6。

当前验收结论：G5-PAPER-v2通过；新增15/全套241项测试通过，44固定回放一致。该结论需最新G5凭证输入哈希全部有效，严格作者fidelity仍未通过。阶段6未开始，且本轮不启动。
