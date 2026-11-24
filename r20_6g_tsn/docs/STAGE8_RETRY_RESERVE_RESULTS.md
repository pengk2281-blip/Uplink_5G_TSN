# 阶段8：重传余量可达性与历史约束核查

本轮结论：mixed-deadline旧反例已修复，支持保留“时序保护+历史约束”的研究方向；尚不支持把VQ作为唯一核心创新，也不支持立即正式PPO重训。G1～G7继续有效，G8仍false。未修改正式83场景、冻结PPO、旧checkpoint、旧C、旧诊断/原型凭证及R16源码。本文件是本轮新增记录，不替换历史报告。

## 1. 之前的VQ确实有过正结果，为什么现在不成立

回查到R222原始产物，不能把历史结论概括为“VQ从未有效”。

| 证据 | 实际检验对象 | 实际结论与范围 |
|---|---|---|
| `artifacts/legacy_5g/logs/r222_gateway_vq_shaping_probe.json` | R16 heavy_beta、单训练seed42、5个配对评估run；影子网关回放丢弃量reward整形，A1 λ=.5、A2 λ=1 | phi=.75主cell下，A0=3573.2，A1增93.8（约2.625%，CI[75.82,111.78]），A2增109.8（约3.073%，CI[84.16,135.44]）；预注册V0/V0b/V1/V2/V3通过 |
| 同R222非主cell | phi=0 anchor | A1由3258.6降至3077.2，约−5.57%；历史正结果本身也不是全场景无代价 |
| `artifacts/legacy_5g/logs/r224_aggregate.json` | 训练seed42～46的独立seed层统计口径 | 无误差sigma=0时增量CI[−53.425,102.705]含0，`sigma0_gain_significant=false`、V-C1/V-C3不通过；sigma=.25的增量CI[7.770,78.070]为正，因此不能说旧方法所有多seed工况都无效。R222配对评估run置信区间仍不等于训练seed稳定性证明 |
| 当前R20 Stage8正式五臂、三seed证据 | 冻结整数内核，逐流deadline proxy债务作为状态/指导信号 | C−A=[0,+5,0]，C−A_pad=[0,0,+1]；没有稳定可归因核心增量 |

旧R222机制是 `N_suc−λ·waste_sf`，waste来自确定性影子网关回放，服务3包/125μs、窗口2slot、cap24；旧动作调整资源/解码产出节奏。当前Z是 `[Z+M−.1N]^+` 历史约束余额，动作只是合法候选packet选择。二者并不是同一机制。当前CQF gate能力8000pkt/s、无线最大2000pkt/s，旧“抑制网关突发/丢弃”主瓶颈在当前限定环境下较弱，但相位/deadline仍可成为瓶颈。

因此保留旧条件性正证据；撤回的是“已证明跨环境、跨seed普遍有效”这一过强推断。公式非负性或影子状态一致性也不等于策略增益、端到端可靠性保证或队列稳定性。全部上述旧材料被本轮entry哈希保护。

## 2. 预定义与实现边界

在运行新规则前冻结 `configs/stage8_retry_reserve_probe.json` 和 `STAGE8_RETRY_RESERVE_PLAN.md`；输入另存 `artifacts/stage8_retry_reserve/suite_precommit.json`。旧24诊断case仍使用401/402/403三个outcome trace、1632个生成报文/方法。它们是诊断集，不是正式83场景的新版本。复用168个旧控制回放（其中P0三训练seed共72个）；新规则共96次主回放。另有三个边界case的9条分支、六组左右镜像历史反事实，不用于选择超参数。

所有规则使用G4同一内核、容量、整数时钟、失败序列、CQF相位、原action mask、分母和reward。新规则只返回原candidate action index，没有packet改写、资源预订、reward缩放或神经网络更新。历史score使用与Z相同的已结算proxy标签；不能读取真实未来delivery/CQF/失败。

命名：P0=原冻结PPO，P1=旧单成功机会guard，P2=纯Z排序，旧P3=P1+Z；P1R=重传余量guard，P3R=P1R+Z，HR_EWMA/HR_cumulative=P1R+对应历史统计。EDF保留为独立控制。

## 3. 严格因果的重传余量

对当前已ready报文p，绝对deadline为d，剩余attempt预算 `b=2−attempt_count`。公开UL日历中的机会j含整数开始s_j、结束e_j与容量B_j。冻结名义成功交付时间：

`x_j=e_j+decode+forwarding`

`E_j=phase+(floor((x_j−phase)/CQF_cycle)+2)·CQF_cycle`

这里+2分别来自“严格早于边界才入本批”的下一边界，以及一整个CQF服务周期，完全延续G2/G3/G4定义。名义机会集合：

`S(t)={j | s_j≥max(t,ready), B_j≥PDU_bits, E_j≤d, b≥1}`。

一次失败后补救链集合：

`C2(t)={(j,k)∈S(t)² | b≥2, s_k≥e_j+decode+feedback+retry_preparation}`。

H=2若C2非空，否则S非空时H=1，否则0。H_skip在删去当前机会后重新计算。原始剩余UL数量不能代替H：反馈/准备、剩余attempt预算、CQF相位都可能阻断重传链。分类额外区分：有一次补救余量、多次名义成功机会但无法串成重传、仅一次孤立成功机会、物理不可达；已是第二次attempt的报文不可虚构第三次尝试。

固定字典序动作代价为 `(tier, −history_score, deadline, packet_id)`：

1. tier0：H>0且H_skip=0，当前最后成功机会；
2. tier1：H=2且H_skip<2，当前最后可保留一次失败补救的起点；
3. tier2：其余当前名义可达候选。

P1R history_score=0；P3R=Z；EWMA/累计只替换score。可达性层优先于任何债务，避免较不紧迫但高债务的流抢掉另一包最后成功机会。该顺序是预定义研究规则，非3GPP规定、非全局最优证明。

### 可靠性边界

本轮目标是结构性保留“一次失败后可补救”的预算，未新设每流99%业务目标。在iid、两次都真正有资源的条件下，名义成功潜力为 `1−p²`：p=.1时.99，p=.7时.51。若给定rho，所需m满足 `1−p^m≥rho`；p=.7、rho=.99需要13次，已超过冻结最多2次，不能截断后称达标。p=1且rho>0无法靠有限重传满足。

H只是单报文、无未来竞争的条件可达性。相同机会可能被其他报文占用，未来CQF实际入队冲突也可能发生；没有预留，不能将H=2称为端到端可靠性保证。在线不使用outcome oracle；离线oracle只核对物理上界和解释损失。

## 4. trace401：反例已修复，增量不专属于VQ

| 方法 | 按期/96 | worst-flow violation |
|---|---:|---:|
| P0冻结PPO seed42 / 7 / 19（旧回放） | 91 / 63 / 91 | 9.375% / 100% / 9.375% |
| EDF、P1、P1R | 91 | 9.375% |
| P2、旧P3 | 90 | 9.375% |
| P3R | 92 | 6.25% |
| HR_EWMA | 92 | 6.25% |
| HR_cumulative | 92 | 6.25% |

两个关键packet是 `b011:f0`、`b014:f0`，产生tick分别675840、860160。在各自产生后7688ticks的首个UL，新规则得到H=2、H_skip=1、tier1；同刻较长2ms deadline的候选H=2、H_skip=2、tier2，即使后者Z较高也不抢前者补救起点。

| 相对产生的事件 | tick | 说明 |
|---|---:|---|
| UE初始ready | 7124 | 冻结标准条件预算 |
| 首传开始/结束 | 7688 / 9880 | 首传此trace实际失败，选择时不可预知 |
| 解码/反馈就绪 | 10976 / 13168 | 完整失败反馈链 |
| 重传准备完成 | 20292 | 每次失败后重新准备7124ticks |
| 重传开始/结束 | 20856 / 23048 | ready比UL早564ticks |
| 第二次解码/转送入CQF | 24144 / 25680 | 冻结解码1096、转送1536 |
| CQF service / delivery | 26880 / 30720 | 入队余量1200ticks=39.0625μs，恰好1ms交付 |

旧guard在7688时看到20856仍有名义成功机会，所以没有触发；旧债务规则允许较长deadline包先发。被延迟报文若20856首次发送失败，重传ready为33460，已超过30720deadline。新guard不预知失败，仅提前识别 `2→1` 的补救余量损失。

P3R相对旧P3恢复上述两包，丢失原本按期packet数为0；相对EDF恢复 `b012:f2`，丢失数也为0。本trace总数由90升92，超过原91目标；这只是固定trace上的修复，不是任意负载无损保证。P1R仍91，说明修复主要体现于“保护时序+历史选择”组合，而非单独guard总吞吐提升。

## 5. 旧24诊断case完整结果

表内为按期数；新三种历史方法在24case中逐流生成/失期计数和worst-flow指标全部相同。下表将三者合并呈现，但保留各自完整事件文件。

| 场景 / outcome trace | 生成 | EDF=P1=P1R | P2=旧P3 | P3R=EWMAR=累计R |
|---|---:|---:|---:|---:|
| feasible 401 | 64 | 64 | 64 | 64 |
| feasible 402 | 64 | 64 | 64 | 64 |
| feasible 403 | 64 | 64 | 64 | 64 |
| 双流tight 401 | 64 | 32 | 32 | 32 |
| 双流tight 402 | 64 | 32 | 32 | 32 |
| 双流tight 403 | 64 | 32 | 32 | 32 |
| 三流burst 401 | 96 | 64 | 64 | 64 |
| 三流burst 402 | 96 | 64 | 64 | 64 |
| 三流burst 403 | 96 | 64 | 64 | 64 |
| mixed deadline 401 | 96 | 91 | 90 | 92 |
| mixed deadline 402 | 96 | 96 | 96 | 96 |
| mixed deadline 403 | 96 | 96 | 96 | 96 |
| 高失败 401 | 64 | 23 | 24 | 24 |
| 高失败 402 | 64 | 19 | 19 | 19 |
| 高失败 403 | 64 | 24 | 26 | 26 |
| CQF不利 401 | 32 | 0 | 0 | 0 |
| CQF不利 402 | 32 | 0 | 0 | 0 |
| CQF不利 403 | 32 | 0 | 0 | 0 |
| 持续双失败 401 | 32 | 0 | 0 | 0 |
| 持续双失败 402 | 32 | 0 | 0 | 0 |
| 持续双失败 403 | 32 | 0 | 0 | 0 |
| 持续过载 401 | 96 | 64 | 64 | 64 |
| 持续过载 402 | 96 | 64 | 64 | 64 |
| 持续过载 403 | 96 | 64 | 64 | 64 |
| 合计 | 1632 | 1021 | 1023 | 1025 |

P0旧冻结PPO seed42/7/19对应合计1021/931/1021；这里只读旧回放，没有新训练、没有挑seed，也不能从这些总数发表方法排名。P1R相对P1和EDF全部24case按期数不变；P3R相对P1R增加4包，分别mixed401+1、高失败401+1、高失败403+2；相对旧P3仅mixed401+2。P3R本24case没有逐case总按期回退，但不能外推。

公平性：双流tight从worst-flow100%降50%，Jain从.5升1；三流burst和持续过载从100%降34.375%，Jain从2/3升.999512，总数不变。这些改善此前纯历史排序已能实现，三种新历史编码同样实现，不能归因于新guard或VQ独有功能。

事件选择：P1R/EDF有22/24case的逐packet选择序列完全一致；P3R/EWMAR、P3R/累计R各23/24完全一致。指标相同不等于动作/事件/时延全相同。完整差异case保存在analysis，避免夸大“完全等价”。

损失分解：mixed401有2个双失败packet，P3R另2个竞争/策略待分解损失；知道未来结果的离线oracle最大93，实际92，不能把1包oracle差直接算成因果策略错误。持续双失败是channel-induced；不利CQF的强制fail→success分支没有deadline内重传链，是channel/timing coupled；过载有硬容量损失。每个分类保留原始全生成分母，不把物理不可行样本删掉来美化指标。

## 6. 三个额外边界case：与EDF不同，但没有普遍吞吐优势

三个输入在suite_precommit中预先登记。同一公开可达前缀：7688发送明确packet ID `old`，后续idle至38408tick；不能把容器的第一候选当作old。该前缀只是构造状态，不是正式主评估策略。

| case | 当前可达状态 | EDF/旧P1/纯Z | 新规则 | 分支结果与解释 |
|---|---|---|---|---|
| retry_vs_new_packet | old已失败、长deadline；new未尝试、当前为其最后保留重传起点 | old | new | serve old/new均总按期2；规则确有不同语义，但不证明吞吐提升 |
| last_success_over_retry_reserve | old deadline仅少1tick，当前已是其最后成功机会 | old | old | serve old总按期2、serve new只有1；tier0正确压过tier1 |
| two_retry_demands_one_resource | 两包都曾需要同一补救资源 | new | new | idle为0，serve任一为1；单包H=2无法保证多包都补救 |

执行时发现第三case的前缀如按action1会发送new，已改为明确ID old，并仅重建该边界分支证据；未改变主suite、机制公式/参数/主结果。当前单元测试覆盖“前缀不依赖candidate容器顺序”。

## 7. 六组相同瞬时状态的历史反事实

左右分支交换两流历史，保持当前完整31维数值、tick、candidate ID、mask逐项相同。两个当前候选均只有一个可按期名义机会，serve a或b各新增1包；吞吐最优动作集合相同，流级约束最优动作可能相反。评价真实累计最差失期率，另报max Z，不能用“降低Z”目标循环证明Z必要。

| 历史case | Z / EWMA / 累计的动作关系 | 最差真实累计失期率反事实 | 推论 |
|---|---|---|---|
| one_miss | 三者均优先曾违约流 | 正确方向50%，反方向100% | 历史有用，但非VQ独有 |
| three_misses | 同上 | 75% vs 100% | 同上 |
| mixed_history | 同上 | 50% vs 75% | 同上 |
| long_memory | Z与累计选旧累计压力流，EWMA选最近失败流 | 8/17=47.059% vs 9/17=52.941% | 该EWMA有短记忆局限；累计仍能替代Z |
| same_counts_different_order | 两流N=20/M=2相同，Z为0/1.8；Z/EWMA区别于累计tie | serve任一都为3/21=14.286%；max Z不同 | Z含顺序信息，不证明本累计违约率目标下有更好动作 |
| unequal_flow_packet_counts | a:N20/M3/Z2.7；b:N2/M1/Z.9；Z/EWMA选a，累计选b | Z/EWMA为2/3=66.667%，累计为1/3=33.333%，吞吐都+1 | 最强反例：债务数量与违约率目标不一致，不能声称VQ支配普通统计 |

因此VQ不是原31维瞬时state的可逆函数，也不是纯失期计数器；它跨packet保存累计缺口并允许成功结算释放。但“信息不同”不等于“策略价值更高”。对于本轮正式诊断指标，普通统计可取得相同增量；在特定历史下累计失期率比未归一化Z更符合worst-flow目标。不能通过事后更换目标为max Z、调权重或归一化来掩盖反例。

## 8. 创新结构及训练决定

建议工作方向改为“重传余量感知的期限可达性 + 流级历史约束调度”。

- 方向A：保留精确时序下 `H_now→H_skip` 补救余量损失判别和tier分层；它修复真实旧反例，且与EDF存在动作差异。主24case纯P1R没有总吞吐增量，尚未证明是独立核心方法创新。
- 方向B：保留历史信息这一问题，但Z、EWMA、累计比例作为并列控制；当前VQ仅为一种辅助编码，不再指定唯一创新载体。
- 联合机制：固定trace支持保护紧迫包后利用历史缓解竞争，但仅有有限诊断证据，无正式多seedPPO因果增益、约束界或稳定性证明。
- 训练决定：不启动正式PPO重训。当前未满足“Z优于普通历史统计”的用户条件，且guard本身相对EDF的广泛独立价值仍需证据。若继续，先限定目标是累计rate还是超预算量，再用可解释有限反例验证资源冲突和混合负载，保持三种历史控制；不能重新挑有利正式场景/seed。

“考虑HARQ时延/反馈来满足deadline可靠性”不是自动的新概念。已有[Avranas等的反馈时延与IR-HARQ优化](https://arxiv.org/abs/1805.01332)和[Anand/de Veciana的URLLC资源与HARQ优化](https://arxiv.org/abs/1804.09201)涉及相关问题。本轮没有证明与这些工作的具体差异；候选创新若成立应落在本项目精确R20-adapter/CQF耦合的可达性判别及流级历史目标，后续需专门查重和分析，不能仅靠更名宣称新颖。

## 9. 文件、独立核对及状态

新增隔离文件：`mechanisms/retry_reserve.py`、`experiments/stage8_retry_reserve_probe.py`、`verification/validate_stage8_retry_reserve.py`、`tests/test_stage8_retry_reserve.py`、新config、本计划/报告及 `artifacts/stage8_retry_reserve/`。没有修改旧机制、scheduler、RL、model或历史文档。

新验收入口独立从原始整数配置和事件history重建S/C2/H/H_skip/tier，不调用新guard公式；重建各tick前已报告Z/EWMA/累计统计，复核动作选择；核对全部共享输入、完整分母、容量oracle、三组边界9分支、六组相同状态反事实，以及mixed401确定性重放。在线规则不能读取未来arrival/outcome的测试已加入；使用公开未来资源日历不等于读取未来随机结果。

entry保护2730份既有源/配置/checkpoint/凭证/回放/历史资料。新增20项专项测试通过；常规discovery与正式runner均391项全通过（94.120s / 94.977s，退出0）。独立核对10,785个候选机会链/历史score/动作，全部一致；mixed401重放一致，六组历史反事实重新计算一致。文件哈希及完整结果见本目录 `prototype_review.json`、`ordinary_discovery.txt`、`formal_runner.txt`。此凭证只表示正负诊断证据有效，**不表示G8通过**。

最终研究状态：G1～G7=true；G8=false；无新训练、无后续阶段、无端到端约束保证声明。原q仍只是固定calibration coefficient，本轮不调用它修补结果。
