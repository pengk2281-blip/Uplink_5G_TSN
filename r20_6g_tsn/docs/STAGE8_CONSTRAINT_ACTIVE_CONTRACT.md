# 最后一次约束活跃验证：冻结合同

2026-10-03。用户明确授权一次新的、有边界的机制验证；不延长旧工况训练、不搜索固定系数。G8保持false；G1～G7、原83场景、全部旧checkpoint和报告保护。新入口为 `experiments.stage8_constraint_active`；所有新证据在 `artifacts/stage8_constraint_active/`。

## 1. 需验证的前提

“约87%窗口只有一个动作”包含空队列，必须分别报告空窗口、非空强制窗口和非空多候选窗口。旧压力集已含异质周期和期限，旧Z不只是state-only，上一轮也已使用动态约束成本。本轮不把无增益唯一归因于自由度不足。

## 2. 唯一新机制及数学边界

在flow i已到期、首次结算的批次q，N_i是全部已生成报文数，M_i是ACK可确认的按期交付缺口：

`g_i(q)=M_i(q)−epsilon_i*N_i(q)`；`Z_i(q+1)=max(0,Z_i(q)+g_i(q))`。

Z初始化0，跨packet/CQF/UL保留，只在完整episode结束后reset。deadline相等的delivery按期；late/double failure/未调度均计入分母。只读取已生成的local packet、已返回ACK、公开CQF服务规则。反馈早于转送加CQF服务，且无线产出间隔>2 CQF周期、无背景时，该代理与实际结果一致；超范围直接拒绝，不承诺通用端到端观测。

递推直接给出 `sum_q g_i(q) <= Z_i(Q)−Z_i(0)`。若累计N→∞且Z/累计N→0，则limsup累计M/累计N≤epsilon_i。二次Lyapunov量满足 `ΔL_i≤Z_i*g_i+.5*g_i²`。有限reset、多seed正结果、有限峰值均不证明稳定性。这是标准队列约束工具，不是本项目原创定理。

动作UL时刻j，先固定当前乘子：Z组 `lambda_ij=Z_i(t_j)`；E组 `max(0,EWMA_i(t_j)−epsilon_i)`；C组 `max(0,cumulative_i(t_j)−epsilon_i)`。E/C也知道相同SLA、用同一过去标签；EWMA alpha沿用1/4。三者原始尺度不同是结构差异，不能把结果归因于信息唯一性。

动作→真实事件链→deadline→g→离线policy update。保存每个动作前的lambda，不以未来Z重新定价动作。对每流构造从j起未折扣残差回报G_ij。成本优势为 `A_cost_j=sum_i lambda_ij*(G_ij−b_i_previous)`，b只取已经完成的过去episode的均值，初始0。不存在“iteration=CQF cycle”隐含假设。

actor损失为 `−E[min(ratio*A_reward,clip(ratio)*A_reward)]+E[max(ratio*A_cost,clip(ratio)*A_cost)]`，保留原value/entropy项。两通道共用原reward优势std，V=1固定单位参考，不调参。base critic继续仅拟合原真实按期reward GAE。该sample近似称 **primal-dual/Lyapunov-inspired PPO**，不是作者CPO、精确DPP求解器，不继承其收敛或约束保证；过去常数baseline降低偏差来源，但不是已证明一致的cost critic。

## 3. 五组匹配控制

L0：原PPO目标+原物理mask；L1：L0+原冻结H/retry-reserve mask；L2-Z/E/C：L1+相应历史输入和上述动态成本通道。

全部39输入：原31维+4候选有界lambda/(1+lambda)+4已配置epsilon。L0/L1历史槽置零但SLA信息同样开放。没有新logit prior、shadow、reward直接扣lambda*Z。原两层128 MLP、GAE、Adam、gamma/lambda/clip及所有数值设置不改。原31维纯PPO证据不覆盖，本轮L0为新维度匹配控制；不能称冻结baseline被重训。

H_now/H_skip只使用公开日历、准备/解码/反馈/CQF时序，保护最后首传/失败补救起点；不使用未来TB结果。是单报文名义可达性，不是所有报文联合可达性或可靠性保证。Z只在H允许的动作之间影响梯度，不覆盖mask。

## 4. 少量新增业务场景及来源

保留20B、30kHz、350bit单机会、整数时基、原CQF、iid p=.1。新增有限明确traffic，不修改正式study profile和83集。

| 模板 | 周期ms | deadline ms | epsilon | 业务解释 |
|---|---|---|---|---|
| heterogeneous_SLA | 2/2/4/4 | 2/2/2/2 | .10/.15/.20/.25 | 快速控制与较慢监测、不同研究SLA |
| mixed_period_deadline | 2/4/4/8 | 1.5/2/3/3 | .10/.15/.20/.25 | 多时间尺度deadline需求 |
| burst_recovery | 2/2/4/4 | 2/2/2/2 | .10/.15/.20/.25 | 第四流只在中间半个horizon出现，检查积累/恢复 |
| light_attempt_overload | 2/2/2/2 | 2/2/2/2 | .10/.15/.25/.30 | 首传负载恰好2000pkt/s、含重传平均需求2200attempt/s |

另保留无失败控制和4流2ms周期/1ms期限、epsilon=.1的物理不可行控制；不混入主统计。2ms/20B及mixed traffic业务动机参考3GPP TS22.104 v16.5.0 §5.5、Annex A.2.2.1。表中全部组合、deadline和宽松epsilon是**研究假设**，不是标准工业可靠性目标；标准示例latency<transfer interval，不能据此称本表D=period为标准值。

训练前分别核查：所有核心模板的无失败因果参考都能交付、至少25%非空窗口有>=2非idle合法候选、所需期望成功/尝试必要容量界不违反。无失败可行和平均率界不是随机条件下全部SLA联合可行的证明；若高债务来自不可行目标，必须与policy失误分开。

## 5. 一次有限预算与成功/停止规则

24episode×128ms（四模板轮换），五seed42/7/19/101/202，五arm=25训练。每个seed相同初始化、相同预生成packet/TB trace、相同预算；只用last，不挑best。完整drain，不截断尾包。新评估4核心+2控制×3 trace种子801/802/803×256ms=18case，加原83=101case。所有方法都跑，CPU耗时除外可重复。

主终点：12核心case等权，再flow等权的 `mean[max(0,miss_rate_i−epsilon_i)]`。Z相对L1/E/C各至少4/5seed改善、平均≥1百分点、seed级t95上界<0，并每seed整体按期率损失≤1百分点。5seed小样本、三比较为联合门槛，不据packet伪造样本量。worst-flow、SLA满足比例、窗口违约、Jain、尾时延/未交付、Z峰值/终值全部报告，不用择优指标改结论。

即使技术全通过，也不自动打开G8。未达到联合门槛则本次VQ优化正式停止，不再续episode或搜索系数；保留Z作约束建模/对照，已验证H作方法核心。若达到门槛，还须核查因果性、可归因策略变化、跨工况收益和保护证据后另行G8研究验收。

## 6. 来源及使用限制

- [ETSI/3GPP TS22.104 v16.5.0](https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/16.05.00_60/ts_122104v160500p.pdf)：仅混合业务/2ms小包业务动机，不提供本研究宽松SLA数值。
- [Neely作者讲义 Eq75及Lemma VI.1](https://ee.usc.edu/stochastic-nets/docs/network-optimization-notes.pdf)：队列递推与约束含义；算法实际能否稳定另需证明。
- [Achiam等 CPO原文](https://arxiv.org/abs/1705.10528)：约束RL背景及本近似边界，不声称实现CPO或继承其保证。
- 原整数配置、H、PPO主体和全部历史来源只读；来源登记本轮通过独立新合同补充，不改受保护canonical SOURCE_REGISTER。
