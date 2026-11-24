# Stage 8C后继索引：VQ创新空间研究

2026-10-04。用户最新授权的版本化研究探索；不回写历史索引、算法、报告及stop锁。主八阶段编号不变，**G1～G7=true、G8=false**。当前不以G8闭环为目标。

## 当前已完成

| 工作 | 状态/结论 | 文件 |
|---|---|---|
| 历史入口保护 | 9618文件哈希校验；旧Stage8B No-Go/B1未准入不变 | `artifacts/stage8c_novelty/entry.json` |
| 原题目/混合流审查 | 题目保持working title；当前以period/deadline/ε异质为主，不等于已实现所有TT/event/BE业务合同 | `VQ_NOVELTY_GAP_ANALYSIS.md` §1、5 |
| 有范围的文献审查 | 16来源，14本地副本（含摘要网页）；3来源全文取得受限；未认证原创性 | `source_register.json`、`search_audit.json`、`sources/` |
| 三候选数学与信息权限 | C1机会条件化债务控制、C2类别/存活约束VQ、C3条件性跨域预算向量 | `VQ_NOVELTY_GAP_ANALYSIS.md` §6 |
| 无训练精确反例 | 10组/19项：整数边界、偿债余量、共同机会、run历史、类合同、硬/平均、不可行债务、预测双计、分域cutoff、无线不可控下限 | `mathematical_cases.json` |
| 阶段范围 | 完成8C-1及8C-2的初步反例；未实现/训练新机制、未跑held-out | `review.json` |

本轮最终保护复核：9618项变化为0，G1～G7凭证有效；新的19项数学检查通过。584项普通/正式全套测试是前轮历史结果，本轮未重跑完整测试和训练。审查入口`research/stage8c/review_evidence.py`只读历史并输出新的版本化review，不改变旧G8凭证。

JSON默认在`artifacts/stage8c_novelty/`。独立精确算术入口为`research/stage8c/check_mathematical_cases.py`，不调用已有G2 helper、事件内核、RL或随机trace。文献采集入口为`research/stage8c/collect_sources.py`，使用带pypdf的文档运行环境；下载失败如实登记，不执行模型训练。

## Stage 8C分段计划

| 子阶段 | 产物 | 准入/停止 |
|---|---|---|
| 8C-1 文献与缺口 | 本轮报告、来源/检索登记 | 完成有范围审查，不等于新颖性认证 |
| 8C-2 数学与无训练反例 | 补读近邻、业务合同、C1/C2因果有限状态case集、等价性证明/反例 | 新业务约束/联合机会确有差异；失败则淘汰，不训练 |
| 8C-3 单一主候选最小实现 | 新版本机制、validator、单测，历史方案保留 | 最多一个；不改G2/G4/83场景和PPO baseline |
| 8C-4 小规模开发 | 预登记场景、预算、seed、动作原因/风险标签 | 先冻结研究合同；当前未授权/启动具体训练 |
| 8C-5 冻结与多seed | 算法/接口/预算hash | 开发成立后，先定认证规则再看结果 |
| 8C-6 共享环境公平对照 | Z/EWMA/cumulative/近邻经典控制/PPO/FDRS | 同可观测信息、业务约束、资源、trace；不把新业务状态只给新方法 |
| 8C-7 题目/创新点定型 | 机制贡献、性能与边界分级 | 不要求必须得出正结果，不静默改G8 |

## 8C-2下一步具体清单

1. 补读Choi TWC2023全文、Zhou dual-mode作者稿、Yang enhanced Multi-CQF全文。先比较递推、结算时钟、可行动作与证明假设，再判断新颖性；无法取得则保留未闭合项。
2. 选择明确的周期控制与软实时监测应用；登记deadline/period与survival time或K、统计预算η的来源。没有来源的示例值不进入正式配置。
3. 定义generation order、deadline label/report time、连续失期状态和业务不可用状态的边界；验证late delivery不自动撤销旧miss，跨episode是否延续，稀疏event流不用periodic run假装survival time。
4. C1有限状态枚举：两包共享两机会、三包机会冲突、已反馈重传、CQF边界前后1tick、高Z当前不可达、同单包H不同共同资源区域、主动idle可能有价值等。续策略只对已收到反馈响应；不得使用未来实际随机trace。
5. C2反事实：相同Z/累计率不同run；相同history不同业务容忍；相同H不同Y；相同Y不同可偿还机会；短时过载后恢复；平均SLA满足但出现burst；无线双失败不可控；逐流与class约束重复。
6. 等价性对照：DBP/普通有限窗口drift+完整业务状态是否产生同一动作；EWMA/cumulative控制器也获得run/class/H，防止额外信息制造增益。若结果相同，不称新VQ原创。
7. 对预测risk严格单列estimated/realized；检查同一packet重复计入风险、截断和错误预测造成的偏置。暂不增加risk-VQ。
8. C3仅做条件审查：阶段报告是否可获得、TSN阶段是否有可控瓶颈、ε分域是否有业务依据；当前不准以缩减CQF容量激活候选。

## 明确的准入边界

后续RL算法尚未选择；当前没有新网络、checkpoint、seed或预算。保留Stage 8B失败和全部VQ-augmented PPO作为基线/动机。研究新授权只覆盖本轮数学和文献工作，不把旧No-Go改为Go。

只有能够回答“已有方法缺什么、业务为何需要、新状态/约束多表达什么、RL为什么必要”，并通过信息/可控性/非冗余/近邻对照审查，才进入实现。否则继续报告未知或淘汰候选，不用训练结果反向制造缺口。

## 2026-10-04 后继：业务合同与控制缺口审查

用户明确授权更新本索引及最近邻矩阵；旧版原字节归档于`artifacts/stage8c_contract/entry_snapshot/docs/`，旧收据与历史算法不回写。新入口保护9699文件，结果以`artifacts/stage8c_contract/review.json`为准。

| 项目 | 本轮闭合/新增证据 | 正式产物 |
|---|---|---|
| C2合同 | 优先time-based communication service unavailability；count只是辅助/另约合同 | `C2_BUSINESS_CONTRACT_REVIEW.md` |
| K与η | 标准availability较宽端η_time=10^-6；K=1仅条件诊断；η_count仍unknown，receiver status-report延迟仍unknown | `business_contract.json` |
| count vs time | 同F,F,S及count超限，首次/重传恢复DOWN为49919/61439ticks；同99%按期的分散/burst历史DOWN为0/541439ticks | `mathematical_cases.json` |
| 更强业务SLA可行性 | 冻结p=.1、max2attempts下，标准周期控制实例乐观time不可用下界8.14359×10^-5 >10^-6；不改G2参数，不承诺无法满足的SLA | C2报告§6 |
| C1严格控制差异 | 三包相同独立H2/2，静态LDF/DBP选A、exact选B/C；Z/2权重下A最优续2.889、B/C3.04119；不是全体finite-horizon drift缺陷 | `C1_DBP_CONTROL_GAP_ANALYSIS.md` |
| C1因素归因 | 去retry/CQF首动作严格差消失；feedback置0差仍在，因此反馈时延不是此例单独原因 | `structural_ablations` |
| G4无训练交叉 | 64iid outcome组合×4首动作=256回放、260检查；独立DP/G4期望差0，全生成分母正确、overflow0 | `kernel_crosscheck.json` |
| 两类业务vector | 平均miss与time survival目标冲突，同总按期.9但DOWN不同；有限budget区域可明确不可行，不称全局稳定域 | `VECTOR_VQ_CONSTRAINT_CONFLICTS.md` |
| 最近邻核查 | 新增全文SmartDPSS/5G CG；S02已含ACK和重传；Choi/Yang全文仍未取得，访问结果明确保存 | 最近邻矩阵§5，`source_review.json`、`retrieval.json` |
| idle证据分级 | 742旧固定续策略probe中59次idle较好，不证明全局必要；本轮4组exact目标均存在不差的非idle | C1报告§6 |
| provenance/C4 | 非互斥因果标签仅诊断；admission/feasibility已有强近邻；不提出新C4 | vector报告§6～7 |

### 本轮结论与准入

- G1～G7继续有效，G8=false；不训练RL、不启动held-out、不改正式83场景/PPO/checkpoint。
- 数学35检查+G4 260检查，共**295个新增证据检查**，不是新增295个单元测试；历史584项普通/正式全套是继承结果。本轮禁止训练，而完整旧测试发现包含训练smoke，所以未重跑该全套。
- C1是最接近后续控制原型的候选，已经闭合**局部静态规则严格落后联合DP**；但与强finite-horizon drift框架的新增方法/复杂度差异及近邻全文尚未闭合。
- C2-T业务语义/η_time闭合，递推不自动创新；冻结无线无法满足所选标准availability，接收状态报告控制接口未冻结。C2-A不再用作标准availability主合同。
- heterogeneous vector VQ有合理业务冲突；目前简单survival guard/标准CMDP仍可解反例，没有不可替代新控制律证据。
- **仍不进入8C-3主创新实现。** 不能把满足“静态规则反例”这一必要证据升级为“所有经典控制失效/原创性认证”。
- working title保持《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。RL必要性未认证；第二创新点暂是“异构业务合同下的联合机会条件化虚拟约束控制”研究目标。

下一步仅限：取得两篇合法全文逐式比较；在强finite-frame DP基础上提出并核查可扩展控制/边界；明确time availability接收报告与业务可行性合同。不能通过改失败概率、放宽标准、虚构η_count或新网络来跳过这些问题。

本轮独立入口：`research/stage8c_contract/math_review.py`、`kernel_crosscheck.py`、`register_review.py`、`review_evidence.py`；所有新JSON在`artifacts/stage8c_contract/`。来源采集只是公共资料核查，不是训练入口。

## 2026-10-04 最新后继：固定题目与8C-3A/B/C

最新用户正式固定题目为**《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》**，明确授权开始8C-3A/B并设计3C。本节取代上文“working title/暂不进入8C-3”的当前行动范围；上文保留作历史判断，不回写旧收据。原创性和独立性能仍未认证，没有以用户授权替代科研证据。

新的索引旧字节归档：`artifacts/stage8c_guidance/entry_snapshot/docs/STAGE8C_EXECUTION_INDEX.md`。新入口保护**9725文件**，最终校验以`artifacts/stage8c_guidance/review.json`为准。

| 分段 | 新证据/产物 | 当前范围 |
|---|---|---|
| 8C-3A 混合流VQ | Class A:(Z_avg,Y_time)，Class B:Z_avg；标准业务值与研究目标分开 | `STAGE8C3_MIXED_FLOW_VQ_CONTRACT.md`、`mixed_contract.json` |
| time feasibility | η最低值仅有[8.14359e-5,8.31234e-5]下界/见证区间；选择η_study=1e-4 | 因果A-priority/retry/B-after-success策略，16组G4积分；不是标准1e-6合规 |
| Class B SLA | 新对齐竞争研究合同ε_B=.2，见证miss=.19 | 旧ε_B=.1合同原字节保留；不得混同或宣称旧合同已可行 |
| receiver observation | 125µs固定结算+125µs报告delay，明确research_assumption，所有方法同信息 | actor只见已释放report/watermark；一般pending belief仍待实现 |
| 8C-3B O | forced current action + fixed causal H-protected EDF，最长4UL；联合服务矩阵 | 不使用teacher Q，不拼独立max，不读未来真值 |
| C1解释 | 自身成功概率不足，关键为跨flow边际服务(−.0171,0,+.171) | 严格例H全2/2；O首动作B/C，G4/独立数学相同3.04119 |
| 枚举 | 464预登记状态，RawZ/Z+H/Z+H+O对自由DP一致289/447/451；对同H oracle为249/459/463 | O平均首动作regret约下降85.35%，仍有残余反例，不认证全局充分性 |
| 复杂度 | 5flow/6UL DP359327 states、约38.5s/118.6MB；固定4UL O165 nodes | 诊断数据依机器；截断不同，不宣传等精度加速 |
| 异构冲突 | A～E五类共同目标下teacher支持；Y=0首次中断边界也保留 | `conflict_evidence.json` |
| 8C-3C | flow/constraint/opportunity encoder + cross-flow guidance + feasible action score | `STAGE8C3_RL_DESIGN.md`；仅设计，未实现新网络/训练 |

### 本轮验证与状态

- 263项新数学/内核证据检查；21项新定向单元测试通过。464枚举状态完全重复，合同/冲突/G4证据逐字节重复；CPU/memory计时排除。
- 新G4回放总208次（16合同见证+192机会规则），不调用新RL或训练。
- 历史584项普通/正式全套通过是继承证据；本轮未重跑包含训练smoke的全量discovery，不将21项定向通过冒称全量605通过。
- 原R16源码、旧profile、83正式suite、历史算法/checkpoint、G1～G7保护文件保持不变；G8仍false。

### 下一步严格边界

现在可进入**8C-3C最小observer/structured actor实现和无训练验证**，不继续讨论是否保留题目/RL。必须先实现pending-report belief或保守区间、vector cost时钟/credit、H及VQ响应测试；随后预登记并冻结architecture/optimizer/场景划分/训练预算/认证指标，才可正式训练。

EWMA/cumulative得到同一timer/H/O/class报告；固定O规则作为强baseline，DP只作小规模teacher。新颖性全文S09/S16仍未闭合；多VQ/rollout/漂移本身不包装成原创。G8不随本轮设计完成而变true。

本轮可复核入口：`research/stage8c_guidance/contract_review.py`、`opportunity_review.py`、`conflict_review.py`、`kernel_probe.py`、`repeatability.py`、`review_evidence.py`。正式参数选择记录在运行前`protocol.json`；无新seed/episode/权重搜索。

## 2026-10-05 最新后继：8C-3C最小实现与无训练审查

本节替代上一节“3C仅设计/observer待实现”的当前行动状态。3A/B文件及全部历史字节保持；进入本轮前已归档旧索引至`artifacts/stage8c3c/entry_snapshot/docs/STAGE8C_EXECUTION_INDEX.md`，入口保护9747个文件。正式结果以`artifacts/stage8c3c/review.json`为准，G8继续false。

| 实现/证据 | 本轮结果 | 入口 |
|---|---|---|
| causal observer/receiver | 125µs结算+125µs测量后报告延迟，保守pending、last-reported watermark；无私有truth补齐 | `structured_rl/observer.py`、`receiver.py` |
| heterogeneous VQ | A:(Z,Y_time)，B:Z+Y absent mask；Z按同deadline batch、Y按ticks积分/释放更新 | `STAGE8C3C_TIMING_CONTRACT.md` |
| joint O | 四公开UL、固定H-protected EDF、Fraction概率分支；pending时间通道保守mask | `structured_rl/opportunity.py` |
| actor | physical20→32→16 + 分离constraint/opportunity encoder + signed cross-flow guidance + H masked score | `structured_rl/actor.py`接口、新增`rl_training/stage8c3c_actor.py` |
| runtime边界 | 初次核心回归发现迁移目录禁止直接torch；按既有隔离结构修正本轮新文件，未改旧validator | `regression_probe_before_runtime_isolation.json` |
| vector settlement | 两cost channel不压成reward；UL transition、release-window credit、全尾部FLUSH；late与drop分开 | `structured_rl/transitions.py`、`adapter.py` |
| 独立参考 | 464状态服务行精确一致；自由DP451/464、同H DP463/464；原反例保留 | `teacher_agreement.json` |
| 冲突/回放 | A–E真实actor方向及独立time delta一致；6开发场景×2重复=12G4回放；原内核同决策结果相同 | `conflict_actor_evidence.json`、`development_smoke.json` |
| 测试 | 64新增定向单测；旧3A/B 21项及无训练核心回归另行执行，最终fresh数量见新review | `tests.json` |
| 冻结 | 6开发+6新认证trace，旧83 hash，A0–A5/E+O/C+O，指标/统计、代码/初始参数 | `pre_registration.json`、`implementation_freeze.json` |

### 准入及限制

- 无训练Go要求十项条件全部通过；通过只允许下一步**8C-4 learner最小开发实现与固定42/7、每seed 6 episode开发训练**。本轮optimizer step=0，认证回放=0。
- 认证集尚未执行。旧83为此前见过的回归block，不能作为新独立held-out；新混合业务认证trace在开发结果前冻结。
- 初始utility readout中性置零且可训练，用于无训练guidance审计，不宣称新policy已经学到性能优势。共同O/业务信息向新同信息E/C对照提供；旧policy/checkpoint保持native语义。
- 精确O仍是四机会近似，有1个同H DP反例；CPU计时不进入G4 ticks，不声称实时部署计算符合deadline。pending保守处理会削弱Y信号，明确保留限制。
- vector learner/critic/update属于8C-4，当前不实例化optimizer。原创性近邻全文S09/S16、独立性能和稳定性尚未认证。
- 原R16源码、G1～G7、旧profile/83场景/算法/checkpoint不变。历史584项完整全套是继承证据；本轮不执行含训练smoke的全量discovery。

可复核新入口：`research/stage8c3c/validate_forward.py`（无训练数学/内核证据）、`review_readiness.py`（冻结/保护/非训练回归）。`freeze_protocol.py`与`freeze_implementation.py`为一次性write-once冻结入口，不能重复覆盖以追逐结果。详见`STAGE8C3C_IMPLEMENTATION.md`及timing合同。
