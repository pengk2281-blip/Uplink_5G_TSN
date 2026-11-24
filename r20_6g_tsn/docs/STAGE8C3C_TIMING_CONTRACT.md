# Stage 8C-3C：整数时钟、报告与尾部结算合同

日期：2026-10-05。题目固定为《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。本文件是3A/B的实现后继；旧模型、凭证和训练产物不回写。G8=false。

## 1. 时基与业务合同

所有事件时间为整数ticks，30720 ticks=1 ms，3840 ticks=125 μs。Fraction用于概率、SLA目标和债务，浮点仅进入网络张量/显示/CPU计时，不累计物理时间。

| 合同 | 周期 | payload | deadline | 平均miss目标 | survival | time目标 |
|---|---:|---:|---:|---:|---:|---:|
| 新Class A | 61440 ticks | 20 byte | 30720 ticks | .1 | 61440 ticks | η_time=10⁻⁴ |
| 新对齐Class B | 122880 ticks | 20 byte | 30720 ticks | .2 | 无 | 无 |
| 历史Class B | 122880 ticks | 20 byte | 30720 ticks | .1 | 无 | 无 |

来源继承`STAGE8C3_MIXED_FLOW_VQ_CONTRACT.md`。η_time=10⁻⁴是research evaluation target，不是标准合规门槛；新的ε_B=.2不修改历史ε=.1。固定结算周期和125 μs报告delay属于research_assumption，不是Rel-20保障。

## 2. 唯一事件排序

使用G4原有 `(tick,priority,key,sequence)` 顺序，只在新的adapter中插入两种事件。G4优先级表未改。

| 同tick阶段 | priority | 语义 |
|---|---:|---|
| 交付 | 15 | delivery<=deadline为按期；先记receiver已发生事件 |
| generation/preparation/ACK-NACK | 20–24 | 只释放当前已发生的本地信息 |
| CQF gate/start/enqueue | 30–32 | 原G4规则，enqueue边界不变 |
| receiver report release | **35** | 只释放此前测量结束+3840 ticks的报告 |
| UL decision | 40 | 读取已释放报告、当前candidate/H，刷新O与actor |
| deadline check/miss | 50–52 | 交付等于deadline不失期；未知结果不提前报告 |
| receiver measurement | **70** | 当前cycle积分/结算完成；本次payload要等3840 ticks才能可见 |

因此同tick的报告释放可以进入当前UL observation，但同tick新测量绝不能进入。新报告和新测量即使同tick，也不是同一payload。

```mermaid
sequenceDiagram
    participant P as G4物理事件
    participant R as Receiver测量端
    participant T as 报告事件队列
    participant O as 因果Observer
    participant A as Actor
    P->>R: 已发生的timely/late delivery、deadline outcome
    R->>R: cycle boundary累计U，结算截止本水位的N/M
    R->>T: report pending，release=end+3840 ticks
    T->>O: 到release tick才传入不可变payload
    O->>O: 更新原始Z/Y、watermark、vector cost ledger
    O->>A: 下一UL读取last-reported状态与pending标记
    A->>P: 当前合法资源上的packet/idle决策
```

报告延迟是**测量区间结束至报告释放**的125 μs；若deadline在区间内，deadline至可见可能为125–250 μs。不能将其宣传为所有packet outcome均固定125 μs可见。

## 3. VQ时钟与缺失信息

- receiver在deadline check后确定M/N。Observer只在对应报告释放时更新Z；同一flow同deadline的全部packet合为一个batch，再执行非负截断，消除packet ID顺序影响。
- 每个125 μs物理测量区间独立积分U；报告释放时按`Y⁺=[Y+U−η_timeΔt]⁺`更新。原始Y单位是ticks，不是miss数量。
- 本地ACK/NACK仅从原Scheduler Context的released feedback历史读取。尚未报告的TB结果不能用于恢复receiver状态。
- pending数量由公共测量时钟和已报告watermark推导。报告未回时保留上次状态，不查询pending payload内容。
- 若公共deadline/TX历史显示可能存在未报告receiver转移，或TB feedback仍pending，对该flow所有动作的ΔO_U置零并记录time-opportunity mask。原始Y和业务通道mask仍保留。这是保守缺失信息处理，不声称完整belief估计。

## 4. Availability积分

沿用3A/B已审定语义：初始UP；第一次deadline miss启动survival timer。DOWN从`first_miss+S+1`开始；积分为每段半开区间与DOWN区间的交集长度。fresh timely delivery恢复UP；late delivery保留为late delivered，不能恢复本合同的fresh communication service。

一个DOWN边界恰等于区间右端时，本区间U为0，下一tick开始累加。Class B根本不存在Y通道，使用None及mask；不能用数值0暗示它具有time SLA。

已验证恢复例：首次miss于30720，fresh交付于142080时U=49919 ticks；若一次重传使恢复延至153600，U=61439 ticks。与独立旧报告积分实现逐整数/Fraction一致。

## 5. 决策、reward、vector cost与credit

一次environment decision=一次实际UL opportunity，包含空队列机会；不是CQF cycle，也不是receiver report。

每个transition保留：action_tick/action、next decision/end_tick、实际新增按期交付reward、逐flow平均deadline cost和availability cost、terminal标记。基础reward保持真实on-time delivery数；不将两个constraint channel压成reward。

平均通道是报告中确定的`M−εN`；时间通道原始为`U−ηΔt`，进入未来critic前另存其除以T_i的版本。两种mask、raw值和测量区间均记录。

报告释放后才生成constraint label，归到**已发生的最近UL决策的窗口**；同tick release35在下一UL40之前，归到上一窗口。首次UL前的报告独立保留为prelude，无动作可归因时不捏造一个动作。一次label只能消费一次。这是明确的release-window结算合同，不声称消除了全部延迟credit问题；未来learner仍需在3C-4实现和验证GAE/vector critic。

## 6. Episode FLUSH

选择FLUSH：停止产生本episode之外的业务后，执行队列中全部既有物理事件，包括late delivery、feedback和deadline；执行第一条不早于最后物理事件的canonical measurement，再释放全部报告。最终transition延长到最后release，terminal reward/cost不丢弃。

进行中的DOWN计至该canonical accounting end；它的timer与Z/Y保留在输出，不伪称恢复或无限时长已结算。独立episode的初始UP是研究初始化，不证明跨episode长期稳定性；若后续采用连续业务，须沿用同一receiver状态和整数时间线，不能靠reset清除债务。

部分截断`run(until_tick=...)`在本adapter中明确拒绝。无packet episode仍完成空报告flush。late/undelivered/radio fail/buffer drop始终分别记录，全部已生成packet保留在N分母。
