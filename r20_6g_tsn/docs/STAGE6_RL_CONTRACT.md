# 阶段6：无虚拟队列PPO合同

日期2026-10-02；合同G6-PPO-v1；本轮用户正式授权进入阶段6，覆盖2026-10-01“本轮不启动阶段6”的历史授权边界。G5-PAPER-v2及FDRS身份不变。本轮仅做RL可用性，不做性能排名。

## 1. 既定范围与算法选择

原八阶段计划§6要求局部摘要、有限合法动作、实际完成奖励、明确折扣/终止、独立权重及不同种子记录。选择单agent masked PPO+GAE，不称完整CMA-PPO或Joint Flow复现。

| 候选 | 现有依据 | 迁移代价与决定 |
|---|---|---|
| PPO优化主体 | reproduction/core/cmappo_v3.py中ActorNetwork/CriticNetwork、CMAPPOAgent._compute_gae/update | 有完整clip/GAE/optimizer实现参考，去除旧CG动作后可用；选作主线 |
| CMA-PPO | 同文件，四CG/CTDE、CTU/重复/GB联合动作与自适应学习率 | 旧动作与冻结whole-TB机会不等价；保留参考，不伪称完整迁移 |
| DDQN | 同文件MultiAgentDDQN，集中式CTU/repetition及旧协议假设 | 必须改动作与回放；没有比PPO更强接口优势，不另做算法 |
| FDRS DRQN/QMIX | 阶段5已冻结A/B+R1 | 保持文献baseline，不把条件语义风险引入新的RL时钟 |

新PPO采用现有网络宽度/层数和lr/gamma/clip工程坐标，重建状态/动作；不加载旧CMA/FDRS权重。保留旧R16源码。标准PPO的clipped目标是训练依据，[原始PPO论文](https://arxiv.org/abs/1707.06347)；优势采用[GAE原始论文](https://arxiv.org/abs/1506.02438)的估计思路，不声称Joint Flow Eq20字面实现。新动作、reward和单agent是明确R20适配，不是6G标准参数。

## 2. 共享内核与依赖隔离

`env.py`只在UL事件前暂停原GatewayScheduledSimulator，通过原Context/Decision选择一个packet，然后交还原handler。初始化调用原run(until_tick=0)创建日历；准备、反馈、再准备、传输、失败、CQF、门控、deadline及完整分母全由G4/G5执行。没有第二套时延模型或环境随机采样。

可训练输入/环境在r20_6g_tsn；可选数值后端在rl_training，与既有baseline_training同样隔离。这样不修改受保护的准备检查器/内核或引入其禁止的直接学习依赖。新后端只包含网络与优化，不含物理模拟；源码哈希同时绑定checkpoint与G6。`verified_stage6()`额外核查迁移目录外4份数值/环境源码，不能仅依赖旧通用checker的目录内输入检查。

## 3. Observation及信息权限

固定K=4，31维：7个全局可观测摘要+每个合法候选6项；无候选以零填充，超过4候选明确报错，不隐藏top-k启发式。

| 输入 | 内容/归一化 | 权限 |
|---|---|---|
| 全局7项 | 当前UL calendar相位、公开CQF相位、当前窗口时长/deadline、当前容量/冻结350bit、本地未报告终止的queue数/K、最近已返回反馈符号、反馈年龄/deadline | 当前Context和静态配置 |
| 每候选6项 | presence、剩余deadline/D、生成后年龄/D、准备完成后年龄/D、已发生尝试数/max_attempts、PDU/current capacity | 已生成且ready的合法packet |
| mapping/mask | 当前候选packet IDs，按原Context的packet_id序；mask0为idle，其余对应当前合法候选 | 不将ID当网络数值，不按EDF或未来结果替策略排序 |

Actor与critic使用同一31维输入。均无未来TB结果/arrival、未发生重传结果、真实CQF队列/未来完成标签。CQF只有配置相位可见；真实交付仅由评估器产生reward标签，不进入下一observation。训练时GAE使用后续已收集的reward，不等于在线actor提前知道这些标签。

反事实测试分别改变未来TB、未来arrival、隐藏CQF占用及已解码但尚未反馈结果，当前Observation必须不变。

## 4. Action与mask

5个离散动作：0=idle，1…4=选择对应候选，分配当前完整12PRB机会（whole TB最多1包）。不决定MCS、路由、HARQ结果、额外资源或gateway offset；共同gateway入口选择固定offset0。mask由原Context合法性过滤形成，覆盖ready/期限可达、PDU容量、RB冲突、同UE重叠。原准入再做资源校验。

空队列/无合法packet保留idle可用；这与“全mask=false导致Categorical崩溃”不同。采样及PPO更新使用同一存储mask，非法概率为0。非法外部命令记录raw_action/reason/tick并原子拒绝，事件不消耗；没有静默裁剪、重采样或自动换packet。

PPO与FDRS共享环境和授权入口，但各自实际控制不同：PPO选UL packet、FDRS选gateway offset并沿用FIFO radio。当前只验环境公平性，不从这次小case结果推导算法优劣。后续without/with虚拟队列必须保持相同PPO动作和资源权限。

## 5. 决策/环境/训练时钟

- 一次decision/environment step=处理一个UL opportunity，再运行所有非决策事件至下一UL机会或完全结束；空机会也算一步。
- CQF cycle=3840ticks，UL机会间距为13168/17552ticks；不能称iteration=cycle或step固定0.5ms。
- 所有事件、deadline、UL与CQF边界保持整数：1ms=30720ticks；网络特征的浮点归一化不用于推进时钟。
- reward是上一决策窗口中**新发生的真实按期交付数**；未交付/迟交付reward0，但仍保留生成分母。主项无形状奖、VQ、Lyapunov或长期pressure。
- gamma=.9按UL决策步定义，非物理ms或CQF cycle。GAE lambda=.95；terminal后不bootstrap。非均匀步长的折扣是明示训练设计。

| 核对路径 | 实际交付 | reward结算 |
|---|---|---|
| 首传 | action@7688，delivery@19200 | 下一UL@20856返回+1，没有预先假定成功 |
| 首败后重传 | feedback@13168、ready@20292、action@20856、delivery@30720 | 完整drain后的terminal返回+1，deadline等号按期 |
| 两败 | 所有真实失败及失期保留 | 总reward0，generated=1 |
| 纯CQF边界case | 原gateway trace直接交付/失期，无UL动作 | reset完成drain，initial_reward记真实交付，不伪造训练action |

## 6. Episode与训练recipe

一episode是一条有限已冻结的训练trace。环境处理到所有事件清空；terminated=true，truncated=false。不存在本版时间截断；mid-episode reset报错，避免丢分母。每个完整episode做一次PPO更新，4epochs×minibatch32；GAE归零隔离episode。最后的纯idle机会允许收到延迟真实reward。

24episodes，每条4个20byte周期packet，period4ms/deadline1ms；每第四条增加同tick另一flow、deadline2ms的有限竞争反例。反例明确不冒称修改后的首版single-flow配置。Trace seed314159，在任何策略之前按packet/attempt产生p=.1 iid序列；policy不读取这份未来序列。训练IDs与阶段5评估IDs不同，评估trace未用于训练。24条trace共102生成包。

种子42和7，各24episodes；另从头重复42一次以核查初始化、采样、更新、日志/checkpoint的字节重复性。CPU单线程、deterministic algorithms。网络actor/critic分别2层128/ReLU/LayerNorm；Adam lr=.001、eps=1e-8；gamma=.9、clip=.1、lambda=.95、entropy=.01、value coef=.5、gradient clip=.5。所有值在configs/stage6_ppo.json，非Rel20参数或最优性主张。

## 7. Checkpoint与可重复性边界

每run保存initial.pt、last.pt、逐episode/动作/observation/reward/value/logprob/update日志与manifest；只部署seed42 last，不按评估性能挑best。checkpoint含模型、optimizer、Torch RNG、seed、update count、config与profile/data/runtime hashes。加载拒绝旧/foreign合同或当前绑定不符的文件。

同seed重复验证仅针对当前CPU/Python/Torch版本；不保证跨设备版本逐bit一致。保存episode边界所需optimizer/RNG状态，未实现mid-episode环境恢复。本轮没有声称完整resume训练实验。日志和checkpoint重复已核查，不将其称为多种子性能稳健性。

## 8. G6验收与后续边界

硬条件：完整PPO环境/训练、可追溯obs/action/reward/clock、因果与mask反例、整数事件、reward与实际完成数一致、不同种子记录及同seed重复、checkpoint加载、冻结11场景评估、旧44回放不回退、G1～G5及159项已绑定输入不变、全部回归通过。

原八阶段定义G7为迁移模型/baseline验证，G8为创新接入。最新用户将未来VQ比较称作阶段7；这是后续编号/范围需显式对齐的问题。本轮遵守共同的阶段6范围，**不实现任何VQ，也不提前验收G7/G8**。G6通过后具备原方案阶段7前置条件；不意味着跳过迁移验证直接进入创新。

为了保持G5输入哈希有效，已绑定的旧DOCS_EXECUTION_INDEX/MIGRATION_PROGRESS作为截至2026-10-01的记录保持字节不变。阶段6当前索引/进度另记STAGE6_EXECUTION_INDEX.md，机器状态更新stage_status，不重写旧G5凭证。

## 9. 全量回归的历史生命周期前提（显式，不跳过）

第一次普通unittest discovery运行276项时，仅原阶段2的test_arbitrary_populated_legacy_fields_cannot_enable_training失败；其固定断言ready_for_rl_adaptation=false，未在fixture中注明G5关闭。原进度§8已明确17宽泛legacy字段是历史跟踪，不是实际输入；check_migration使用独立的已验收study_profile及G1～G5真实凭证。当前G5合法通过，因此canonical与填零tracking的视图都为ready，并不是由填零获得权限。最初怀疑guard错误，依据上述代码和文档更正归因。

不修改checker、不修改原测试、不跳过断言。新stage6_regression显式只为该原阶段2断言提供内存内G5关闭fixture，仍执行原断言；其它测试使用当前G5开放状态。另增两项真正的开放/关闭对照：开放时canonical/填零tracking的就绪、参数与gates结果一致；关闭时两者均不能开启训练。fixture结束自动恢复loader，磁盘状态从未改变。原失败日志/凭证留在artifacts/stage6/entry并绑定。

正式全量入口为python -m r20_6g_tsn.verification.stage6_regression；G6凭证明确标注此fixture。**不能声称未经生命周期fixture的裸unittest discovery已全通过**，它仍保留那项不适用于开放G5的历史绝对断言。新全量是278项（新增37），所有原断言均执行，实际通过与否以G6凭证为准。这是测试前提修正，不是算法错误掩盖或生产readiness豁免。
