# 阶段8：期限可达性与逐流历史债务的确定性原型核查

2026-10-03。**G1～G7持续有效，G8仍false；不训练、不调参、不改正式83场景或冻结PPO。** 本轮只新增隔离原型与证据。旧C继续作为辅助/历史消融，q=.90357817仍是固定calibration coefficient，本原型不使用它。

## 1. 已完成的范围与定义

先读取当前阶段7/8合同、旧诊断报告及凭证，以最新凭证优先；历史MIGRATION_PROGRESS/原索引止于较早轮次，未将其历史G5状态当作当前状态。旧文件全部纳入进入快照。本报告为新增进展记录，不覆盖既有冻结报告或验收门槛。

采用[预定义原型合同](STAGE8_REACHABILITY_DEBT_PLAN.md)及configs/stage8_reachability_debt_probe.json。复用旧24case（8类×trace401/402/403），32批次，不挑seed。七个规则共168次新G4完整回放；P0是冻结31维PPO A三个训练seed的72份既有、已认证诊断回放，读取校验而未冒称重新训练或新跑72次PPO。另有4组相同瞬时状态/相反历史的反事实，每组左右×3动作完整drain。有限suite并非正式83场景或正式RL消融。

对候选p、当前t，令F_p(t)为公开UL日历中满足ready、容量和名义成功交付≤deadline的合法机会。名义交付为：

`E(end)=CQF_boundary(end+decode+forwarding)+cycle`

其中strict boundary为`phase+(floor((entry-phase)/cycle)+1)×cycle`。如果F中没有start>t的机会，则L_p(t)=1，否则0。跳过资源机会不新增准备时间；已失败且再次准备完成的候选按当前ready检查。全部为integer ticks，不访问未来TB/arrival或隐藏CQF实际状态；这是单包、假设成功的个体可达性，不能承诺后续竞争资源。

原逐流Z不修改：`Z_i^+=[Z_i+M_i−0.1N_i]_+`，按已到deadline的因果ACK代理标签结算，跨包/周期保留，episode reset=0。一次代理失期+0.9，一次代理按期−0.1，截断非负；不是实际隐藏delivery真值，也不是队列稳定或端到端可靠性证明。

动作代价采用字典序`(1−L_p, −Z_flow, absolute_deadline, packet_id)`。保护层不能被大债务越过；lambda_z=1，无扫描。只输出原合法action，G4处理所有无线/反馈/CQF/交付/分母；不改PPO observation/reward/action/network或mask。

| 标签 | 规则 |
|---|---|
| P0 | 冻结原31维PPO A，policy seed42/7/19 |
| EDF | absolute deadline、packet ID（本suite与冻结EDF顺序一致） |
| P1 | last-feasible guard、deadline、ID；不使用历史 |
| P2 | −Z、deadline、ID；精确保持旧debt-only控制 |
| P3 | guard、−Z、deadline、ID |
| H_recent_guard | 同guard，最近8包代理失期率 |
| H_ewma_guard | 同guard，alpha=1/4代理失期EWMA |
| H_cumulative_guard | 同guard，累计代理M/N |

三个history控制与Z用相同已结算代理标签，没有额外信息。EWMA同刻N包以批次均值更新，衰减(3/4)^N；滚动窗口同刻按packet ID明确排序。这些是本轮预定义研究假设，不是标准参数。

## 2. 全24case结果（负结果保留）

下表按trace401/402/403列出。最差流违约率以所有该流生成包作分母；Jain按各流真实按期比例计算，全零时为null。

| 场景 | EDF/P1按期数 | P2/P3按期数 | P1→P3最差流失期率 | P3的解释 |
|---|---|---|---|---|
| 可行双流 | 64/64，64/64，64/64 | 相同 | 0→0 | 没有可改善压力 |
| 双流持续窄期限竞争 | 每case32/64 | 相同 | 100%→50%（−50个百分点） | 按期均分16/16；Jain .5→1，不创造资源 |
| 三流burst | 每case64/96 | 相同 | 100%→34.375%（−65.625个百分点） | 按期22/21/21；Jain 2/3→.999512 |
| mixed deadline | 91/96，96/96，96/96 | **90/96，96/96，96/96** | 9.375%→9.375%，0→0，0→0 | trace401未修复，flow0多失2包、flow2少失1包 |
| p=.7持续失败 | 23/64，19/64，24/64 | 24/64，19/64，26/64 | 81.25→62.5%、90.625→71.875%、84.375→59.375% | 固定失败trace下分配不同；不是可靠性保证 |
| 不利CQF + 强制先失败 | 每case0/32 | 相同 | 100%→100% | 无期限内成功重传路径 |
| 持续双失败 | 每case0/32 | 相同 | 100%→100% | outcome不可修复 |
| 持续过载 | 每case64/96 | 相同 | 100%→34.375% | 3000 pkt/s超过2000 attempts/s，只能重新分配损失 |

每方法全suite1632包：P0三个policy seed按期1021/931/1021；EDF=P1为1021；P2=P3为1023；recent为1026；EWMA为1023；cumulative为1024。不能由这个汇总做算法排名：相同p=0定义的三个trace结果重复，并非三个独立随机实验；suite含不可行反例，episode短，rule没有神经训练预算。

**P3与P2在24/24 case的逐tick选包完全相同。P1与EDF也在24/24完全相同。** 不是只有最终数值相同。这种固定包长/同UL容量/同传输时长下，名义成功交付时刻随UL机会后移而单调不减；若有last-feasible包，最早deadline的合法包也处于该层。因此guard-only排序在此域退化为EDF，不能将其换名包装成独立创新。

P3相对P1在12个case改善最差流，在12个不变；总按期1个case少1包、2个case各多1/2包、其余不变。对P0 seed7也非逐case优势：例如高失败401的最差流P0=59.375%、P3=62.5%。没有跨所有PPO seed稳定优势证明。

## 3. mixed401没有修复：不是实现漏算，而是guard定义不足

关键packet为b011:f0与b014:f0。相对各自generation_tick：

| 时间/条件 | EDF | P3 |
|---|---|---|
| 首机会7688–9880 | 调度flow0 | 调度更高债务的长deadline flow |
| guard此时 | flow0还有20856的成功路径 | L=0；flow0后续1机会，其他flow后续3机会 |
| flow0首次传输 | 7688，失败 | 20856，失败 |
| 反馈后准备完成 | 20292 | 33460，已超过30720 deadline |
| 重传 | 20856，成功 | 无期限内合法机会 |
| 完整交付 | 30720，恰好按期 | 未交付 |

b011当前flow0 Z=0、flow2 Z=.7；b014 flow0=.7、flow1=.8。当前hard guard都没有触发，因为还存在一次名义成功机会。下一机会guard触发后确实选择了flow0，但已经损失重传余量。原理上的缺口是**只保护最后首传成功机会，没有保护最后“首传+可能重传”时间路径**。

这里未向online策略提供已知失败；上述失败只是回放后的因果诊断。不能把未来TB结果喂给guard，也不能承诺保护重传路径一定提升总量，因为它会消耗竞争机会。本轮保留失败合同，不追加一个调到91的P4，更不重训。专项单测保存90/96及两个packet的一次失败事实；测试绿不代表研究假设成立。

## 4. history-stat对照：历史有价值，但没有证明Z不可替代

累计统计+guard双流为50%，三流/过载为34.375%，高失败与P3相同；mixed401为91/96、最差6.25%，比P3多1包、最差改善3.125个百分点。EWMA所有24case的按期/最差流与P3相同（逐tick选包23/24相同）。recent在双流为56.25%略差；高失败26/20/25，mixed401为91且最差6.25%，不是统一胜出。全量结果包含两者优势和代价。

因此Z与原31维瞬时状态非冗余，**但非冗余不等于相对于普通历史统计具有独立优势**。本suite没有满足用户的第6条正式训练前提。Z保留为一种有明确目标ε、截断和长期记忆的历史统计/积分控制表示，不能据此宣称VQ必要。

## 5. 状态可辨识性：4组反事实验证

one_miss、three_misses、mixed_history、long_memory各构造左右历史互换；之后共用相同末反馈、相同当前两包、.75ms期限。原31数值、tick、候选ID、mask完全相同。两者总吞吐最优动作集合始终同为{服务a,服务b}，但**真实累计最差流失期率**的最优动作左右相反，已脱离仅以Z自定义目标的循环论证。

例one_miss：历史a失1/b成功，当前服务a将最差累计失期降至50%，服务b仍100%；交换历史后正确选择反转。long_memory：a前8失后8成功，b前14成功后2失，Z=(6.4,1.8)，recent=(0,.25)，cumulative=(.5,.125)。服务a后最差8/17，服务b后9/17；Z/cumulative选择a，recent/EWMA选b；左右互换后反转。说明有长期历史必要性，不能证明债务比累计统计更优。

## 6. 物理不可行与失期归因

独立offline枚举单包首传成功/失败后反馈准备再成功路径，再对至多3包的资源冲突组件穷举互斥。所有成功UL入口落入不同CQF服务批次，确认此suite无需遗漏CQF联合占用约束；只在这种窄域给出精确trace-oracle，超域显式拒绝。oracle不传给select。

| 类别 | 证据 |
|---|---|
| timing_infeasible | 无任何名义首传成功路径；独立1tick-deadline单测覆盖，本24case无此类个体 |
| channel_all_attempts_failed | 双失败场景每case32包；高失败case分别26/34/25包；mixed401两包 |
| channel_timing_coupled_no_retry_path | 不利CQF强制失败后无合法成功路径，每case32包 |
| capacity unavoidable | 双流窄期限至少32/64损失；三流和过载至少32/96损失，不能逐包唯一指定牺牲者 |
| contention_or_policy_not_uniquely_assigned | 个体可行但实际未按期；不全部冒称算法导致 |

mixed401 oracle=93/96；EDF91、P3 90。高失败oracle33/25/31，对比规则结果保留差距，但oracle预知失败，**随机trace的差距不证明因果调度可避免**。全成功资源反例的oracle差可判纯时序调度缺口。所有生成包都留在分母；未交付和双失败未删除。

ε=.1并不总可行：双流窄期限的平均最低失期.5、三流平均最低1/3，已经超过目标；债务不能凭空修复资源短缺。不能宣称长期约束达到或队列稳定。

## 7. Constraint-PPO最小概念对照（未训练）

公开合同：最大化原真实按期reward，单独定义逐流代理成本J_i=M_i/N_i、约束J_i≤ε_i。控制块只使用已结算历史，`lambda_i^+=[lambda_i+eta(J_i−ε_i)]_+`，策略更新用reward advantage减lambda加权cost advantage，cost critic/dual时钟与UL决策时钟分开。未给它伪造实验结果。N=1且eta=1时该乘子积分与Z递推形式等价；N不同则ratio/count需明确归一化。VQ和普通乘子并非天然不同算法。

奖励与约束分开建模有经典依据：[CPO，ICML2017](https://proceedings.mlr.press/v70/achiam17a.html)；乘子积分反馈与振荡问题见[PID Lagrangian，ICML2020](https://proceedings.mlr.press/v119/stooke20a.html)。这些支持对照结构，不能替本系统提供理论保证，也不是本课题新理论。

## 8. 研究决定与下一步边界

**当前P3不值得进入正式RL训练。** 未优于P2、未修复mixed401、与简单history控制无独立优势，三条关键前提未满足。保留“瞬时状态缺少流级历史公平信息”的问题证据；当前VQ作为辅助历史/约束表示，暂停以它为核心创新的训练路线。不以该有限失败证明所有VQ方案无效，也不放弃6G-TSN迁移主线。

建议下一步仍只做因果“重传余量/可恢复路径”保护的数学合同与小反例：检测当前不发是否会失去可容纳一次失败的首传+重传路径；与EDF、当前last-success guard、累计历史统计 matched比较，并检查该保护自身的容量/吞吐反例。不同可恢复预算k必须先绑定研究目标，不能知道哪包未来失败后再选k。预算不可行时单列，不承诺修复。

若以后通过上述反例且有独立增量，再规划PPO最小接入：原31维主体冻结，先将公共可达性代价作为显式policy wrapper并记录干预；历史对照同时包含Z与普通统计。原mask不悄改，原reward先不改，新增输入/dual/训练版本与匹配基线单独登记。当前没有实施这些改动，未建议马上扩observation或重训。

G8旧研究验收继续false，未降低要求。“原型证据有效”和“创新有效/G8通过”是两种结论。G1～G7与原R16、旧C、PPO和所有训练产物严格按入口hash保护。

## 9. 文件与复核

新增mechanisms/reachability_debt.py、experiments/stage8_reachability_debt_probe.py、configs/stage8_reachability_debt_probe.json、tests/test_stage8_reachability_debt.py、verification/validate_stage8_reachability_debt.py及本轮两份合同/结果文档。输出隔离于artifacts/stage8_reachability_debt，不覆盖旧证据。

- 原型入口：`python -m r20_6g_tsn.experiments.stage8_reachability_debt_probe`。
- 证据及回归入口：`python -m r20_6g_tsn.verification.validate_stage8_reachability_debt --run-tests`；退出0仅指原型证据/回归有效，G8仍false。
- [全case/逐流指标与反事实](../artifacts/stage8_reachability_debt/review.json)、[选包等价与失败轨迹](../artifacts/stage8_reachability_debt/analysis.json)、[本轮证据认证](../artifacts/stage8_reachability_debt/prototype_review.json)。每次新回放保存完整事件和代价。
- 新增17项专项测试，总计371项；常规discovery与正式runner均全部通过。2543项既有绑定文件hash未变，G1～G7继续有效，原G8 blocked凭证未覆盖。本轮prototype_evidence_valid=true仅认证证据与技术回归，研究检查明确保留false。
