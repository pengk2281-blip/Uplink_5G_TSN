# Stage8：影子网关机制迁移诊断（2026-10-03）

## 正式结论

**G1～G7=true；G8=false；不推荐启动正式PPO重训。**

旧R222正结果仍是条件性证据。本轮按冻结83场景、既有PPO seed42/7/19 checkpoint完成249次纯推理回放：S1/S3未提供任何独立动作区分，不能以旧环境约2.6%～3.1%增益证明当前环境中的影子网关reward有效。新原型技术验证通过与创新验收通过是两个不同判断。

当前缺的是**可被无线决策改变的下游风险及其独立增量**，不是λ未调好或训练episode不够。本轮不增加拥塞、oracle背景、可见真实CQF或动作自由度来制造信号。

## 合同与数学定义

时基30720ticks/ms；只读已经生成的本地packet、已执行TX、已返回ACK/NACK、公开UL日历及服务规则。actor仍31维，action/mask/reward/权重均不改变。真实CQF occupancy、未来arrival/outcome/event堆、未来scheduler动作不进入shadow。本轮使用Stage6的seed42/7与Stage7的seed19纯PPO最后checkpoint；不是再训练Stage8的A/B/C，也不宣称三者具有新的匹配训练样本。

对已经返回的成功ACK，重构：

`entry = ACK_tick − feedback_ticks + forwarding_ticks`。

严格CQF边界：

`b(entry)=phase+(floor((entry−phase)/cycle)+1)×cycle`，`delivery=b+cycle`。

这在冻结的固定时延、无隐藏背景、offset=0范围内与真实事件链一致。它是本地预测，不是对未知背景下真实下游状态的观测。已确认作业只入账一次；尚未反馈尝试只作为optional success branch，不能写作“确定会进入网关”。

### S1：shadow drop/deadline-loss count

对已确认作业集合J按entry/packetID排序，应用CQF buffer、bit容量、gate及deadline规则，记 `D(J)=|drop(J)∪late(J)|`。分别保存真正drop与late，避免把两者混在一个网关drop指标里。

当前动作a仅允许加入一个合法发送作业。已发但未确认作业及当前动作作业为U(a)：

- `ΔD_lower(a)=0`：当前还没有ACK，不能认定其会产生实际新增作业；
- `ΔD_upper(a)=D(J∪U(a))−D(J)`：全optional成功的保守占用分支；
- 当前动作边际另记 `D(J∪U_pending∪U_action)−D(J∪U_pending)`。

upper是条件风险，不是失败概率/已发生drop的估计。无假定的未来调度继续序列。窗口只扩至当前已知作业deadline或本动作确定性完成边界，已结算的前缀作为累计账本保留，不读取未来episode长度。

### S2：当前动作后的路径与重传余量损失

对当前已知报文计算完整准备/反馈/转送/CQF链的单报文可达集合，得到H_now与H_skip，H∈{0,1,2}表示最多可合法支持几次尝试。未选择报文的 `H_now>0→H_skip=0` 是新增无路径下界；`2→<2` 单列reserve loss。已尝试但ACK未返的报文不假装知道其ready/失败状态，列为unreported。

所选报文的成功/失败分支得到S2范围；真实未来TB结果不参与代价。已无路径与已知最终信道失败单列，不归因于当前动作。

**S2和reserve不是独立的新网关信号：它们是已验证H_now/H_skip的时序控制表达。** 单报文机会存在性也不承诺多个packet均可获得相同未来资源。

### S3：shadow gateway pressure

按CQF批次k统计：`P_pkt=Σ_k[n_k−gate]^+`，`P_bit=Σ_k[Σwire_bits−cycle_bits]^+`，分别计算已确认lower与optional-success upper。禁止把全部ready candidates假设为在当前同一个UL机会发送。

S1/S3对确认及候选作业均可归属flow；本轮以总量作跨域风险探针，不增加新的公平目标。历史Z仍按原 `[Z_i+M_i−.1N_i]^+` 因果结算。

## 冻结策略回放与八组reward

完全执行原actor argmax，只在旁路计算：基础、Z、shadow S1、EWMA、累计失期率、guard+shadow、guard+Z、guard+shadow+Z。记录6399个决策窗口、11088个合法动作分支；gateway-only场景无UL动作，不从中给无线策略构造shadow输入。

历史penalty为各结算批次**结算前**历史分数乘 `(M−.1N)`；Z使用原C的Z_before与delta。shadow penalty为本窗口新获得ACK后可确认的shadow损失增量；guard为当前动作的新增path loss及reserve loss诊断代价。计数系数1是预登记诊断坐标，不是训练中选择的λ；两个时序类别不可冒称两个实际丢包。窗口序列之外的reset initial_reward保留为共同项，不用无UL场景的0决策reward汇总代替其真实交付数。

同时计算未训练的字典序cost排序，PPO概率仅作tie-break。这些排序是候选机制探针，**不是已经训练好的PPO新概率，也不是已观察到的新吞吐改善**。

| 核查项 | 结果 |
|---|---:|
| 正式场景×既有checkpoint | 83×3=249 |
| 决策窗口 / 动作分支 | 6399 / 11088 |
| S1非零loss upper / drop upper分支 | 0 / 0 |
| S3非零超额需求分支 | 0 |
| S2新增无路径非零分支 | 2277 |
| reserve loss非零分支 | 2493 |
| shadow-only相对原PPO偏好变化 | 0 |
| guard-only / guard+shadow相对PPO变化 | 12 / 12 |
| guard+Z / guard+shadow+Z相对PPO变化 | 147 / 147 |
| Z / EWMA /累计统计相对PPO变化 | 165 /186 /192 |
| shadow+guard相对guard-only新增变化 | 0 |
| shadow+guard+Z相对guard+Z新增变化 | 0 |
| shadow-only reward与基础逐窗口一致 | 全部一致 |
| 所有诊断reward的最大绝对值 | 12.15 |

12.15主要来自历史债务pressure，而非影子drop。数值有限只证明本套回放尺度有限，不证明新训练reward的稳定性。

## 结构性零信号证明

这里的证明范围是冻结PPO的UL控制域：gateway offset恒为0，不包含FDRS另行选择的注入offset，也不包含未登记并行下游业务。每次合法UL机会最多承载一个256bit PDU（350bit预算不足两个PDU）。相邻TX结束时刻差最小13168ticks≈428.646μs；固定decode/forwarding保留该间隔。CQF周期3840ticks，两个周期7680ticks。于是下一个无线产出甚至在上一个最晚CQF交付之后才进入网关；不能形成同批或跨buffer重叠拥塞。

无线最高2000次尝试/s，下游gate8000packet/s。这不是仅用平均速率得出安全，而是用最小事件间隔与两周期上界排除突发。

相位、deadline、反馈及PRB overlay都没有增加同一机会内的可发送packet数；按期可达mask又已排除“本次成功仍必晚”的动作。因此各正式合法动作的S1 late与drop、S3 pressure均为0。

正式CQF_background_burst确有CQF overflow，但冻结定义是**CQF-only入口反例**，没有并行无线动作。不能把离线背景到达表或真实网关占用偷偷给PPO。该反例不证明存在当前合法的跨域reward动作分离。

## 六组反事实与独立性

1. **同历史、不同CQF phase：**phase0→1tick使短deadline报文的H_now从2变1；Z不变。新增风险已由重传可达性识别，S1/S3仍0。
2. **同历史、不同反馈时序：**反馈加565ticks使重传ready错过第二机会，H从2变1；不需要未来TB标签。这是单列的有限时序反例，不是改正式配置。
3. **同历史、不同deadline：**长/短期限改变guard tier；S1/S3仍没有新的风险。
4. **同shadow、不同公平历史：**Z在两流间互换会改变Z探针排序，shadow相同。说明时序风险与历史压力可以互补，但不证明必须使用VQ，既有EWMA/累计对照继续有效。
5. **同批两个gateway作业：**projection预测1drop，独立G4服务核也drop1；验证CQF推演数学。该输入不能由冻结UL自然产生，不能计作正式无线机制正结果。
6. **隐藏背景不可辨识：**相同本地可见作业在有/无未报告背景时，影子预测相同、实际交付不同。证明在G1权限下不能承诺任意隐藏背景中的精确预测；不以读取真实CQF修复。

独立validator从保存的公开snapshot/context重新按整数式计算CQF和机会集合，不调用shadow推演helper；逐行核查全部11088分支、历史结算前权重和6399窗口reward。同时比对seed42全部83条旧PPO的packet/events/metrics/rl_steps/config，保持相同语义；CPU耗时不参与事件或指标。

三个既有policy seed各有2133个决策窗口、4次guard偏好变化、0次shadow独立变化。跨seed相同零结果与上面的结构推导相符；不把旁路排序改变解释为已经实现的性能增量。

## 训练入口判定与后续研究结构

因果性、有限尺度、G1～G7保护通过；**独立shadow/history动作分离、正式跨域动作分离、真实CQF风险对齐、多seed的shadow增量均未成立**。因此保持原训练矩阵冻结，不启动PPO重训，不改G8门槛。

若将来有独立业务证据支持一个显式新版本的并行下游业务/可观察背景/聚合无线产出模型，且严格满足信息权限，才重新评估shadow；不能仅为得到非零数值改变环境。

届时预设层次：L0纯PPO；L1重传余量可达性；L2可达性+Z/EWMA/累计三种历史控制；L3可达性+独立shadow；必要时L4再加history。优先相同seed、checkpoint规则、trace、网络和训练钟，只有对应机制变化。本轮只登记条件性计划，未执行训练。

**当前建议：**保留“重传余量感知的deadline可达性”为已观察到机制作用的主候选；历史约束保持多种等价载体的辅助比较；cross-domain shadow risk保留为有条件的研究假设。暂不能将三者组合写成已经验证的新核心方法，更不能将旧R222收益搬到R20或声称长期稳定性/端到端可靠性保证。

## 验收与文件索引

正式机器凭证：`artifacts/stage8_shadow_gateway/prototype_review.json`（prototype_evidence_valid与G8_passed分开）。`analysis.json`记录入口条件和逐seed汇总；`review.json`逐场景结果；`replays/`完整事件及旁路信号；`counterfactuals.json`反事实；`legacy_audit.json`来源核查；`entry.json`旧文件保护；`suite_precommit.json`预登记配置/场景/checkpoint/source哈希。

新模块：`mechanisms/shadow_gateway.py`、`experiments/stage8_shadow_gateway_probe.py`、`verification/validate_stage8_shadow_gateway.py`、`tests/test_stage8_shadow_gateway.py`；配置与PLAN以及本SOURCE_AUDIT/RESULTS三份文档。新增30项测试；全部回归结果以机器凭证和两份日志为准。

本报告是阶段8新增进展附录；受保护的MIGRATION_PROGRESS、DOCS_EXECUTION_INDEX、SOURCE_REGISTER及旧凭证保持原字节，避免历史冻结证据失效。旧R224 sigma措辞纠正见SOURCE_AUDIT，不删除历史报告。
