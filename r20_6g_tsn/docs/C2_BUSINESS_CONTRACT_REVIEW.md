# C2业务合同审查：更新计数与通信服务不可用时间

2026-10-04。Stage 8C-2后继证据；G1～G7=true、G8=false。没有训练、改无线参数或宣称新VQ原创。机器证据：`artifacts/stage8c_contract/mathematical_cases.json`；入口：`research/stage8c_contract/math_review.py`。

## 1. 合同选择

**推荐C2-T：时间型communication service unavailability合同。** C2-A的连续失期超限次数保留为诊断统计/另行约定的更新级SLA，不能代替标准availability。`b`是短期run状态，不是虚拟队列；`Y_time`是长期不可用时间债务，不是已经证明稳定的控制器。

依据：[3GPP TS22.104 V16.5.0](https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/16.05.00_60/ts_122104v160500p.pdf) §3.1、Table5.2-1、Annex A.2.2.1、C.3。该版本是已归档的R16业务要求来源，供Towards6G研究复用，不冒称冻结Rel20无线参数。标准以不可用时间占约定运行时间的比例描述communication service availability。C.3区分逻辑链路、通信服务和application；通信服务恢复不代表设备已经退出安全状态。

本研究**不模拟控制对象/安全动作/application recovery**。因此只能计算通信服务不可用时长，不能将其直接称为闭环稳定、设备存活概率或安全认证。

## 2. 最小两类业务及来源

| 字段 | Class A周期motion control | Class B一般周期实时研究流 | 来源类型/边界 |
|---|---|---|---|
| Payload | 20 byte | 20 byte | A：standard_explicit，Table5.2-1；B：legacy_reused，冻结profile |
| Transfer interval | 2 ms | 4 ms | A：standard_explicit，对应20B行；B：legacy_reused |
| Deadline | 1 ms | 1 ms | A：research_assumption，研究实例选择，满足标准D<T；不是标准固定1ms；B：legacy_reused |
| Survival time S | 2 ms | 不设置存活SLA | A：standard_explicit，同一行；B无存活SLA是研究范围选择，并非所有一般实时业务都没有存活需求 |
| Availability | 99.9999%～99.999999% | 不宣称标准availability满足 | A：standard_explicit，范围而非实测保证 |
| 选用η_time | 10^-6 | 不适用 | standard_derived：1−99.9999/100；取标准范围较宽端是明确实例选择 |
| Average miss预算ε | 0.1 | 0.1 | research_assumption，已有SLA债务研究目标；不是availability/reliability标准值 |
| Count K | 辅助诊断K=1 | 不适用 | standard_derived **仅在固定T、固定D、S=T、严格超过语义下**表示容忍一完整缺失间隔；不是通用floor(S/T)公式 |
| Count预算η_count | unknown，不用于准入 | 不适用 | 标准没有给更新超限比例；不能由η_time直接代换 |
| Service恢复 | 约定为下一条有效、按期的新更新 | 不适用 | research_assumption；迟到旧更新是否可恢复必须由接收业务合同定义 |
| Status报告时延 | unknown | 延续已有平均outcome合同 | 接收端观察结果要进入scheduler必须明确合法反馈接口；本轮只离线观察，不扩G1权限 |

以上是**独立业务审查合同**，不是对`study_profile.json`的改写。机器登记见`artifacts/stage8c_contract/business_contract.json`。标准有transfer jitter/同步等其他要求，本实例理想周期只是研究假设，不等于完整工业要求复现。

## 3. 两种合同的数学区别

更新级：`b_n=0`若按期，否则`b_(n−1)+1`；`e_n=1{b_n>K}`；`Y_count^+=[Y_count+e_n−η_count]^+`。它计数**超限更新**，不是超限事件数、不是不可用持续时间，更不是滑动(m,k)-firm的完整定义。

时间级：首次缺失deadline为`d_first`，等待期间的survival timer为`max(0,t−d_first)`；超过`d_first+S`后服务DOWN，下一有效恢复交付时UP。`s_out(t)`专指**已经进入DOWN后的连续不可用时长**，尚在survival容忍期则为0；二者不能混称。令`o(t)∈{0,1}`为service DOWN状态，`U(a,b)=∫_[a,b) o(t)dt`。预防性控制需要d_first/剩余S，而不是只看DOWN后才增长的s_out。

在记录整数tick的事件间隔`[t_k,t_(k+1))`上：

\[
u_k=U(t_k,t_{k+1}),\quad \Delta_k=t_{k+1}-t_k,\quad
Y_{k+1}^{time}=[Y_k^{time}+u_k-\eta^{time}\Delta_k]^+.
\]

**u、Δ、Y均为时长；η为无量纲。** 若用布尔DOWN，则必须积分/乘持续时间；禁止将0/1直接加到tick债务。无不可用时债务下降，但不会撤销已发生停机或修复设备安全后果。

递推给出`Y_K ≥ Σu_k−η ΣΔ_k`，若`Y_K/ΣΔ_k→0`才足以推出长期时间比例约束。**本轮没有证明任何调度器能令其成立**。这属于经典平均约束虚拟队列结构，不因为u换成outage时长就成为新递推。

### 整数与连续时间边界

标准使用“超过”。本次整数观察器在`d_first+S+1`首次可表示tick进入DOWN，区间用`[start,restore)`；连续时间积分从`d_first+S`开始，单个边界点测度为0。两种记录对每次完整outage相差最多一个tick，即`1/30720 ms`。机器证据同时保存两个版本；不是将1tick迟滞声称为标准实际时延。

## 4. 同计数、不同停机的严格反例

T=S=61440 ticks，D=30720 ticks，历史相同`F,F,S`。首次miss deadline30720，首次严格超S tick92161。两种第三更新均按期：

| 第三更新恢复交付 | Count N/M/超限 | 通信DOWN区间 | 整数不可用U | 连续端点U |
|---|---|---|---|---|
| 首尝试成功，142080 | 3/2/1 | [92161,142080) | 49919 ticks | 49920 ticks=1.625ms |
| 一次重传成功，153600 | 3/2/1 | [92161,153600) | 61439 ticks | 61440 ticks=2ms |

两种普通平均债务/累计miss率完全相同，count超限也相同，停机相差11520ticks=0.375ms。结果来自当前冻结时序，不依赖未来真值指导动作；结果只在交付以后离线结算。

另外，第二次miss deadline92160**恰好等于S边界**，count指标b=2、e=1，但该tick时间合同尚未DOWN；这进一步说明K=1计数只是代理，不能替代事件时间语义。

## 5. 有真实业务依据的99%反例

按上述motion-control实例观察1000次2ms更新：两个历史均10miss、990success、按期率99%。一个把miss分散在50、150、…、950；另一个集中在500～509。成功均按冻结首尝试时延0.625ms恢复。

| 历史 | Count超限 | 整数服务DOWN | 含义 |
|---|---:|---:|---|
| 分散 | 0 | 0 | 下一有效更新在S用尽前到达 |
| 连续burst | 9 | 541439ticks，约17.625ms | 标准服务DOWN语义触发，实际应用可能采取安全措施 |

这是**标准场景上的确定性合同反例**，不是证明99%达到工业可靠性，也未模拟紧急停机损失。它证明“同平均按期率→同业务后果”的推断不成立。

## 6. 必须先作可行性判断

冻结p_TB=0.1且最多2attempts，最乐观每个更新均有完整两次机会，fresh update失败概率`q=0.01`。再乐观地让每个成功更新（含重传成功）都以最早0.625ms恢复。

考虑独立周期更新、T=S=2ms。长度k≥2的失败run导致至少
`(k−1)T−(D−L_min)−1tick` DOWN。平稳完整run频率为`(1−q)^2q^k`，几何求和得到：

\[
\underline U/T=q^2\left[1-(1-q)\frac{D-L_{min}+1tick}{T}\right]
=\frac{1667807}{20480000000}\approx8.1435888672\times10^{-5}.
\]

该**乐观不可用下界**高于η_time=10^-6约81.4倍；可用性上界约99.9918564%。资源竞争、更慢retry恢复只会更差。连续时间版本去掉1tick修正，结论不变。证明条件仅限当前iid模型、两次尝试、所选周期与恢复合同；不推广到相关/自适应无线或所有6G。

因此当前冻结无线模型不可能认证该标准motion-control可用性。**不修改p/尝试数来让候选通过，也不撤回G2～G7：它们验证的研究合同并不承诺这个更强业务SLA。** 这直接支持constraint feasibility/admission先于债务优化，但本身不证明该原理新颖。

## 7. 近邻与准入

survival mode、consecutive-loss保护、weakly-hard DBP都已存在；Choi已有错误序列VQ分析但全文仍缺；普通时间平均指示量队列也不新。新增取得的SmartDPSS全文使用shifted battery保证供电availability，**不是相同outage-duration债务**，不能因标题相近断言完全覆盖，也不能以其不同断言本C2原创。

**C2-T保留为业务/约束表达候选，不进入新控制算法。** 未解决：Choi/Yang全文逐式差异、不同控制律必要性、接收端状态报告合同，以及可满足该业务SLA的独立研究设计。后者需要显式后续授权，不能本轮改冻结参数。Count η继续unknown；time η已从标准availability明确换算，二者不互相替代。
