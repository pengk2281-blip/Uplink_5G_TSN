# 阶段4：最小整数事件内核

日期2026-10-01。沿用八阶段计划的阶段4职责和G4，不新增迁移阶段。当前实现只复现B2冻结配置及既定G3五组反例；不迁移baseline、RL、reward、虚拟队列，不训练，不做Monte Carlo。

## 1. 起点与适用范围

进入时G1/G2/G3当前有效，70项已有测试通过。进入代码版本、56份冻结输入及原10源码哈希保存在[entry_snapshot](../artifacts/stage4/entry_snapshot.json)。study_profile、所有G1/G2/G3绑定输入及凭证保持字节不变；本报告是既有事件合同的实现细化，不重写旧合同或参数。

冻结业务20byte/4ms/1ms，30kHz、slot0 S7/L2、slot1 S5/L2、12PRB；每机会350bit，只承载1个256bit PDU。7124ticks准备预算仍是有条件NR能力预算的应用研究复用，不是设备实测通用时延。概率p=.1/iid仍为未经校准压力坐标。

首版只有单cell服务模型、可注入UE身份以检验互斥、确定性失败序列、单跳CQF。不存在多用户调度机制/物理信道、CTU/SIC、HARQ软合并或完整NR信令/IEEE合规实现。不同UE的例子仅验证资源冲突。随机采样、背景trace、信道波动等未冻结扩展不进入本次内核。

## 2. 模块与入口

| 文件 | 职责 |
|---|---|
| model/timebase.py | 输入时一次转换，精确ticks及normal-CP符号边界 |
| model/config.py | 读取唯一study_profile，验证当前G1/G2/G3，将原始值转换为不可变整数输入 |
| model/traffic.py | 唯一packet_id、周期/显式有限trace、attempt和受保护状态机 |
| model/resources.py | 半开RB×time预留、容量、同UE/同cell互斥 |
| model/radio_service.py | 确定性True=success/False=fail序列，仅在decode消费 |
| model/cqf_service.py | 两个轮转buffer、严格下一边界、链路/gate/buffer约束 |
| model/event_engine.py | 固定事件堆、逐包状态和日志、实际完成、drain |
| evaluation/metrics.py | 全生成分母、按期/晚交付/未交付、尾部、无线资源及bit/s分别记账 |
| verification/stage4_cases.py | 先跑内核，后读独立G3整数预期；12个有限案例对照 |
| verification/validate_stage4.py | 当前前置凭证、案例、全部测试、输入/原件哈希的G4验收 |

最小复跑，从仓库根目录：

```powershell
python -m r20_6g_tsn.verification.validate_stage4 --write-evidence
```

普通API使用同一内核和实际完成记录，未创建训练/评估专用环境。原计划“训练与评估trace相同”的接口集成检验留在接口建立阶段；后续两者必须消费本内核，不复制一套事件逻辑。本次只认证事件内核的确定重放。

```python
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.event_engine import Simulator
from r20_6g_tsn.model.traffic import periodic_trace

cfg = load_model_config()
trace = periodic_trace(cfg, 1)
sim = Simulator(cfg, {trace[0].packet_id: (False, True)})
sim.add_trace(trace)
metrics = sim.run()  # drain全部已经生成/输入的有限trace
evidence = sim.export()
```

没有缺失失败序列时默认成功的分支；实际发生的attempt缺少条目即报错。概率参数只描述来源模型，给定成功/失败短序列不是概率估计。无需创建channel.py来伪装已有路径损耗/噪声实现。

## 3. 整数时基与同刻顺序

1ms=30720ticks，1tick=25/768us。每slot为1112+13×1096=15360ticks。全部运行时间、时延、deadline、CQF判断及event_time+duration均为int，不用浮点ms累计。
timebase仅在加载前接受原JSON binary64的正确舍入整数tick表示；误差须<=半ULP并能round-trip。非整tick输入拒绝；不允许用容差吞掉1tick。转换日志保留原输入和整数值。Fraction用于展示/率，不用于事件时钟。

排序键唯一为(tick, priority, stable_key, sequence)：stable_key为packet_id或机会/边界id，seq是显式最后平局键；输入trace先后不得改变同生成时刻的packet_id顺序。运行中禁止把事件插回过去或已经结束的同刻阶段。

| priority | 事件 |
|---:|---|
| 10 | transmission_complete |
| 11 | decode_complete |
| 12 | transmission_success / transmission_failure（同attempt互斥） |
| 13 | forwarding_complete |
| 14 | cqf_service_complete |
| 15 | packet_delivered |
| 20 | packet_generation |
| 21 | ue_preparation_start |
| 22 | feedback_ready |
| 23 | retransmission_preparation |
| 24 | ue_preparation_complete |
| 30 | cqf_gate_service：冻结已就绪批次 |
| 31 | cqf_service_start：逐包日志 |
| 32 | cqf_enqueue |
| 40 | ul_opportunity：固定准入 |
| 41 | resource_rejected |
| 42 | transmission_start |
| 50 | deadline_check |
| 51 | deadline_miss |
| 52 | undelivered |

这是原合同“完成→到达/确认→队列/门控→资源→deadline”的细分。
delivery与deadline相等时15先于50，算按期；decode与deadline同刻只说明无线解码，不是应用交付。
gate先于同刻enqueue，而且enqueue的目标批次严格晚于入队tick，即使该边界没有门控事件也不能插入本批。
prep-complete同刻机会允许发送；feedback同刻机会已可见，但仍需7124ticks新准备，不能立即重传。generation同刻service不改变已经冻结的CQF批次。

## 4. 状态机、信息和资源

主链generated→preparing→ready→transmitting→decoding→forwarding→cqf_waiting→cqf_serving→delivered。
失败分支decoding→wait_feedback→retry_preparing→ready，以严格递增attempt_id再走链条，最多2次；最后失败等反馈到达后undelivered。终态不可回退，非法跳转报错；每个转移有tick/attempt/before/after记录。CQF-only反例明确使用gateway_transit，不冒充走过无线链。

Packet保留flow_id/UE/cell、生成/绝对期限、状态、次数、首传/重传/decode、CQF入队/服务/交付、delivered/on_time/failure_reason和history。deadline_missed是独立标志，不把在途晚交付包提前从系统删除。

固定准入排序仅(generation_tick,packet_id)，是最小确定仲裁，不是迁移来的公平baseline/EDF研究实现。只读取当前ready状态和已发布资源/CQF配置，未来失败序列在decode前不可见。每一次机会预留整个TB资源，不能因为350−256剩94bit就给第二个包同PRB发送。
重叠且共享RB的不同UE冲突；同UE同cell即便RB不交叠也冲突；相接半开区间允许复用。拒绝不消耗attempt/outcome，包可在后续合法机会再次请求。

原合同要求拒绝**已知完整下游必然迟到**的新尝试，本内核保留该约束，不另允许deadline后重试。已发送/转送/入CQF的包仍完成drain；若实际交付晚于期限，记录delivered=true、on_time=false。CQF/相位层反例用于验证这种晚完成计数，未改冻结配置。

## 5. CQF、deadline和分母

C=3840ticks、phase0、100Mbps、84byte wire frame预算672bit；cycle12500bit、物理18包，gate/buffer限1包。
入队tick t分配到k=floor((t−phase)/C)+1批，buffer_index=k mod2。该buffer collecting，上一批在另一buffer serving；到边界冻结，周期末完成后释放。缓存是真实1包，溢出包保留原因和分母。6.72us序列化已包含周期记账，不额外再加。

deadline_abs=generation+D；交付<=期限按期、>期限晚交付、未交付不按期。所有已生成packet_id保留；尚未生成的未来输入不提前算生成。默认run()排空有限trace及所有在途事件；run(until_tick)是可恢复观察截面，finalized=false时指标为暂时值，pending/尾包仍在生成分母，不当作最终损失估计。
生成到完成、网关到完成、payload bit/s、无线attempt/PRB×symbol分别输出；吞吐观察时长是elapsed_ticks，不把包数率当bit/s。

## 6. G3五组逐tick复现与证据

| G3组 | 当前内核结果 |
|---|---|
| G3-1 单包 | prep7124，TX7688–9880，decode10976，ACK13168；enqueue12512，service15360，delivery19200=.625ms |
| G3-2 一次反馈重传 | NACK13168，retry_ready20292，TX20856–23048，decode24144，ACK26336；enqueue25680，service26880，delivery30720=1ms；两敗在26336结束尝试，无交付且分母1 |
| G3-3 CQF相位 | entry26879→service26880→delivery30720；entry26880/26881→service30720→delivery34560=1.125ms |
| G3-4 同资源两包 | 第一包7688发送，第二包冲突后20856发送；交付19200/30720；同UE不交叠RB也拒绝 |
| G3-5 deadline | actual delivery30719/30720/30721/None→True/True/False/False；四生成包按期2，分母4 |

deadline前后1tick的CQF-only测试明确使用相位3839/0/1ticks来产生真实事件交付，不修改study_profile；effective_integer_config随轨迹保存。这些是边界fixture，不是重新接受的业务场景或实验。CQF输入时刻本来就是G3层反例的给定输入。

验证器先完成模拟，再读取G3独立计算JSON，把精确fraction转成整数预期，比较每次准备、传输起止、decode/feedback、enqueue/service/delivery及判据。12个有限案例、106项具体检查，57项属于五组对照，49项属于整数/时间单调/drain及周期重复检查。正式输出为[case_comparison](../artifacts/stage4/case_comparison.json)、[每场景完整日志](../artifacts/stage4/traces/one_retry.json)、[G4_review](../artifacts/stage4/G4_review.json)。

新增测试文件test_event_contract、test_resource_budget、test_radio_cqf_events、test_deadline_metrics，覆盖tick编码、同刻/因果、状态机、失败与反馈、冲突/容量、buffer/门控/严格边界、去重、等号/迟交付、分母/截断/排空。当前新增46项测试/总116项全部通过；验收脚本发现全部测试后记录实际数量和结果，不以固定passed标志代替运行。

## 7. G4判定与停止条件

只有当前G1/G2/G3凭证有效、冻结输入/原10源码不变、五组所有对照及内核检查通过、全部新增和旧测试通过时写passed=true。否则非零退出、G4=blocked。G4凭证绑定配置、源码、全部测试、G3 oracle、事件规则、本报告、case和trace文件；改输入后凭证不再当前有效。

没有发现需要回退G2/G3的公式/单位问题。重传仍精确零最终余量，CQF准入余量1200ticks=39.0625us但必须严格小于，buffer峰值无空位；p不校准/现实jitter问题未因仿真而消失。不能把短确定性trace通过包装成可靠性达标。

G4通过仅具备下一轮阶段5的进入条件。本轮不运行baseline，也不把随机实验或RL接口提前落地；G5及之后仍未开始。
