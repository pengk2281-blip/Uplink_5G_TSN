> 历史分析版本：保留本报告的研究推导与候选方案。2026-09-30的全文复核发现模型闭合、multi-CG首版范围与贡献强度需修正。当前实施采用[总方案](R16到Rel20_迁移可行性评估与执行方案_20260930.md)、[八阶段计划](R16到Rel20_分阶段执行计划_20260930.md)及[冲突登记](CONFLICT_REGISTER.md)，本报告不直接构成运行配置。

# R16 → Rel-20 6GR / Towards 6G-TSN 迁移深度分析报告

> 用途：指导后续将《A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems》中的 Rel-16/5G NR 空口与调度模型迁移到 3GPP Rel-20 6G Radio Study 框架，并据此形成 **Towards 6G-TSN** 的研究课题、系统模型、算法设计与仿真方案。  
> 核心原则：严格区分 **Rel-20 已明确/已支持的研究框架**、**Rel-20 evaluation/study assumptions**、**仍处于 FFS/未确定状态的机制**、以及 **论文自行定义的研究假设**。  
> 当前依据：3GPP TR 38.914 V20.0.0、TR 38.760-1 V0.5.0、TR 38.760-2 V0.2.0、TR 38.760-3 V0.6.0、TR 38.760-4 V0.0.1，以及原始 5G-TSN 论文。

---

## 1. 结论先行

当前 Rel-20 已经**足够支撑“6GR 研究框架下的空口系统级模型”**，尤其适合资源调度、端到端时延优化、强化学习、6G-TSN 跨域调度这类研究；但它还**不足以支撑最终 6G 协议栈实现、一致性测试或 RF 级商用实现**。

对本课题而言，“足够”的含义不是协议已经冻结，而是一个调度研究所需的数学闭环已经基本具备：

\[
	ext{场景}

ightarrow
	ext{资源坐标系}

ightarrow
	ext{状态}

ightarrow
	ext{调度动作}

ightarrow
	ext{无线传输成功/失败}

ightarrow
	ext{无线时延}

ightarrow
	ext{TSN时延}

ightarrow
	ext{端到端QoS}
\]

可以分别由当前 Rel-20 报告中的 Indoor Factory、6GR frame/resource structure、PUSCH、dynamic/configured grant、multi-CG、buffer/delay status、HARQ、HRLLC latency/reliability 等机制支撑。

因此，后续工作的正确定位不是：

> “把 Rel-16 参数机械替换为 Rel-20 参数。”

而应该是：

> “将原论文的 Rel-16 NR + MCG-GF-NOMA + CTU/SIC 空口模型，重构为 Rel-20 6GR 下的 Indoor Factory + aNB + multi-CG + flexible PUSCH + HRLLC 约束模型，再重新设计跨无线—TSN的动态调度问题。”

推荐课题表述：

**面向 6G-TSN 的工业确定性通信联合流调度方法研究**

或：

**基于 3GPP Rel-20 6G无线研究框架的工业 TSN 联合流调度方法研究**

英文标题可采用：

**Towards 6G-TSN: Joint Flow Scheduling for Deterministic Industrial Communications**

---

## 2. 原论文的 R16 空口模型到底是什么

原论文的核心并不是“完整复现 Rel-16 协议栈”，而是从 Rel-16 中抽取与调度问题有关的机制，并把它们压缩成一个系统级无线模型。

其空口侧核心要素可概括为：

- 5G NR numerology：\(\mu=2\)
- SCS：60 kHz
- 7-symbol mini-slot
- TTI：125 μs
- RB 数量：4
- CTU 数量：64
- MCG（Multiple Configured Grant）
- GF-NOMA
- SIC 解码
- UE Tx power：23 dBm
- 成功判定：固定 SINR threshold = -3 dB
- HARQ/ACK-NACK：以固定 RTT = 4 slots 进入时延模型
- 无线时延：
  \[
  D_m^{5G}=D_m^{wait}+D_m^{tx}+D_m^{retx}
  \]
- 端到端：
  \[
  D_m=D_m^{5G}+D_m^{TSN}
  \]

在 TSN 侧，则主要使用：

- PSFP
- CQF
- AoS
- deadline-aware flow injection

CMA-PPO 的主要作用是动态配置 MCG，优化成功在 deadline 内完成传输的流数量。

因此，迁移时真正应关注的不是“5G 改成 6G”，而是：

> 哪些 R16-specific 机制仍被 6GR 继承，哪些被替换，哪些尚未确定，哪些需要由研究者重新抽象。

---

## 3. R16 → Rel-20：总体上到底“变了什么”

### 3.1 没有发生的变化：PHY骨架没有被推倒重来

当前 Rel-20 6GR 明显延续了 NR 的大量基础设计思想。

TR 38.760-1 已明确：

- UL 支持 CP-OFDM 和 DFT-s-OFDM
- DL 支持 CP-OFDM
- normal CP 延续 NR 思路
- 10 ms radio frame
- 1 ms subframe
- 14 consecutive OFDM symbols / slot
- 12 subcarriers / RB
- 数据编码以 LDPC 为主
- L1 control 以 Polar 为主
- 异步、自适应 HARQ
- 仍保留 PUSCH / PDCCH / CORESET / Search Space / MIMO / CSI 等熟悉的无线机制

因此，从 R16 到 R20 的演进不是：

\[
	ext{NR PHY}

ightarrow
	ext{完全不同的新PHY}
\]

而更接近：

\[
	ext{NR-style PHY skeleton}

ightarrow
	ext{6GR simplified / flexible PHY-MAC framework}
\]

这使得原论文很多“系统级通信建模方法”仍然可以保留。

### 3.2 真正显著变化的，是场景、QoS目标和调度自由度

原论文使用的是相对抽象的 1 km 圆形单基站场景，而 Rel-20 已经给出面向 6G 的 **Indoor Factory (InF)** 模型：

- 厂房：300 m × 150 m
- ISD：50 m
- 约 18 TRxPs / 300 m × 150 m
- 4 / 7 / 30 GHz 候选频率
- 聚合带宽上限：
  - 4 GHz：300 MHz
  - 7 GHz：400 MHz
  - 30 GHz：1 GHz
- 工业 UE：3 km/h
- stationary machine：0 km/h
- AGV：30 km/h
- InF-SL / DL / SH / DH / HH 多种 clutter 场景
- HRLLC radio user-plane latency：1 ms
- Indoor Factory reliability：
  \[
  P_{
m succ}\ge 1-10^{-5}
  \]
  对 32-byte L2 PDU，在 coverage edge 下 1 ms 内完成

因此，新模型的研究目标不应再只是“deadline 内成功”，而应同时考虑：

\[
D_m^{6GR}\le 1 	ext{ ms}
\]

\[
P_m^{succ}\ge 1-10^{-5}
\]

以及：

\[
D_m^{6GR}+D_m^{TSN}\le T_m^D
\]

这使得研究问题从“5G 随机接入 + TSN deadline”升级为“6GR HRLLC + TSN 端到端确定性”。

---

## 4. 当前 Rel-20 已经足够提供哪些空口建模基础

### 4.1 资源坐标系已经足够明确

对调度论文来说，首先要知道资源如何组织。

当前 6GR 已经给出可用于建模的 frame/resource baseline：

\[
T_{frame}=10	ext{ ms}
\]

\[
T_{subframe}=1	ext{ ms}
\]

\[
N_{sym/slot}=14
\]

\[
N_{sc/RB}=12
\]

SCS 方面：

- sub-6 GHz FDD：15 kHz
- sub-6 GHz TDD：30 kHz
- around 7 GHz：30 kHz
- 24.25–52.6 GHz：120 kHz

如果论文选择 4 GHz Industrial Factory + TDD，则：

\[
\Delta f=30	ext{ kHz}
\]

是当前 Rel-20 6GR 很自然的建模选择。

因此可以建立：

\[
\mathcal R = \{(n,t)\mid n\in RB,\ t\in OFDM\ symbols\}
\]

作为新的无线资源坐标系。

### 4.2 PUSCH 调度粒度已经够支撑 RL/优化

当前 6GR 对 PUSCH 已支持：

- single physical carrier 内 physically contiguous frequency allocation
- flexible starting symbol
- 1-symbol time-domain granularity

仍在研究：

- precise frequency-domain allocation granularity
- non-contiguous PUSCH
- multi-slot PUSCH
- Type-A / Type-B repetition
- TBoMS 等

这意味着原论文的“固定 7-symbol mini-slot + MCG offset”可以转化为更灵活的：

\[
t_i^{start}
\]

和：

\[
N_i^{RB}
\]

调度变量。

原来的：

\[
7	ext{ symbols}
ightarrow125\mu s
\]

不应继续作为 6GR 标准事实保留。

### 4.3 Configured Grant 不但没有消失，反而更适合研究

这是迁移分析中最关键的结论之一。

TR 38.760-2 已明确支持：

\[
	ext{dynamic grant}
\]

和：

\[
	ext{configured grant}
\]

并进一步研究/支持：

- 一个 UE 配置一个或多个 CG
- 多个 CG 可同时 active
- UE 每个 cell 同时只在一个 active CG 上发送
- immediate activation
- dynamic activation / deactivation
- dynamic adjustment of:
  - MCS
  - TBS
  - start time
- SPS

这意味着原论文最核心的 **Multiple Configured Grant** 思路并不需要删除。

真正需要改变的是：

\[
	ext{MCG-GF-NOMA}
\]

应重构成：

\[
oxed{
	ext{6GR multi-CG}
+
	ext{flexible PUSCH}
+
	ext{dynamic resource adjustment}
}
\]

新的 action space 可以设计为：

\[
a_i(t)=
\left\{
N_i^{RB},
t_i^{start},
MCS_i,
TBS_i,
A_i^{CG}

ight\}
\]

其中 \(A_i^{CG}\) 表示 CG 激活/选择状态。

### 4.4 网络状态信息已经足够构建新的 RL state

RAN2 已明确支持：

- buffer status
- delay status
- scheduling information reporting

同时 Rel-20 强调 service characteristic awareness。

因此原论文基于 CTU 碰撞状态的：

\[
\{
N^{cc},
N^{sc},
N^{ic},
N^{suc},
N^{fail}
\}
\]

可以重构为更符合 6GR 的：

\[
S_t=
\left\{
B_t,
D_t,
L_t,
\gamma_t,
N_t^{suc},
N_t^{fail}

ight\}
\]

其中：

- \(B_t\)：buffer state
- \(D_t\)：delay/deadline status
- \(L_t\)：resource load
- \(\gamma_t\)：channel/SINR/CQI

### 4.5 成功/失败和无线时延也已经可以闭合

原论文用固定阈值：

\[
\gamma\ge -3	ext{ dB}
\]

判断 SIC 成功。

在新的模型中，更合理的方式是：

\[
\gamma_m

ightarrow
MCS_m

ightarrow
BLER_m

ightarrow
P_m^{succ}
\]

Rel-20 RAN1 已经给出足够多的 PUSCH evaluation assumptions，可支持这类建模，例如：

- carrier：0.7 / 2 / 4 / 7 / 30 GHz
- 4/7 GHz TDD：30 kHz SCS
- CP-OFDM / DFT-s-OFDM
- 20 / 100 MHz 等系统带宽
- RB allocation 参考：
  - small：4 / 8 RB
  - medium：24 RB
  - large：48 RB
- CDL-A/C/D / TR 38.901 channel
- UE Tx power 可采用 23 dBm（PC3 等 evaluation assumption）
- HARQ 机制为异步、自适应

因此新无线时延可重写为：

\[
D_m^{6GR}
=
D_m^{queue}
+
D_m^{sched}
+
D_m^{tx}
+
D_m^{retx}
\]

端到端：

\[
D_m=
D_m^{6GR}
+
D_m^{TSN}
\]

---

## 5. 哪些东西从 R16 到 R20 基本没有必要改变

### 5.1 TSN部分基本可以保留

CQF、PSFP、TSN switch、queue、deadline、flow 等都属于 IEEE TSN 侧，不会因为无线网络从 5G 演进到 6G 而失效。

因此可以继续保留：

\[
D_m^{TSN}
\]

PSFP admission / policing

CQF forwarding

AoS 或 freshness-related state

### 5.2 核心端到端问题结构仍然成立

原论文最本质的结构：

\[
D_m^{radio}+D_m^{TSN}\le T_m^D
\]

在 6G-TSN 中仍然完全成立。

真正改变的是：

\[
D_m^{5G}
\]

内部的形成机制。

### 5.3 CMA-PPO 框架可以保留，但 state/action/reward 必须重构

CMA-PPO 作为求解非凸、非平稳调度问题的方法本身并不依赖 5G。

建议新的 reward 至少显式考虑：

\[
r_t=
lpha N_t^{succ}
-eta N_t^{deadline\_violation}
-\gamma N_t^{reliability\_violation}
-\eta C_t^{resource}
\]

更进一步可加入端到端 slack：

\[
S_m(t)
=
T_m^D
-
D_m^{elapsed}
-
\hat D_m^{TSN}
\]

使无线调度真正感知 TSN 剩余时延。

---

## 6. 哪些 R16 机制必须重构或删除

### 6.1 GF-NOMA

当前 Rel-20 6GR 并没有把 NOMA 定为标准上行多址方案，因此：

\[
GF	ext{-}NOMA
\]

不能直接写成“6GR 标准机制”。

最稳妥的处理是采用 OFDMA/PUSCH + multi-CG 作为主模型，NOMA 如需保留，只作为 candidate/baseline。

### 6.2 CTU

原论文中的 CTU 依赖 GF-NOMA 框架。在 6GR multi-CG / PUSCH 模型下应删除，改用：

\[
RB 	imes OFDM\ symbol
\]

作为主资源单位。

### 6.3 SIC

当前 Rel-20 没有把 SIC 定为 6GR uplink mandatory receiver，因此不能继续作为标准事实。

### 6.4 固定 SINR threshold = -3 dB

该值来自原论文具体 NOMA/SIC 模型，不能直接迁移。

建议替换为：

\[
BLER(\gamma,MCS)
\]

### 6.5 7-symbol mini-slot 与 125 μs TTI

当前 Rel-20 没有给出最终独立的 6GR mini-slot 定义。

因此新的建模方式应依赖：

- 14-symbol slot baseline
- flexible starting symbol
- 1-symbol granularity

### 6.6 RTT = 4 slots

Rel-20 当前已明确异步、自适应 HARQ，但没有确定统一的：

- HARQ process number
- ACK/NACK timing
- K1/K2
- fixed RTT

因此原论文固定的 4-slot RTT 必须删除，改为参数化。

---

## 7. 哪些东西当前还没有最终确定

当前尚未完全确定、但不妨碍系统级研究的主要内容包括：

- 最终 mini-slot 定义
- precise PUSCH frequency allocation granularity
- multi-slot PUSCH 最终规则
- CG 具体 L1 resource mapping
- CG 完整 Stage-3 RRC/DCI signaling
- grant-free user-data 最终机制
- NOMA / CTU / SIC 是否进入最终规范
- HARQ exact timing
- ACK/NACK exact RTT
- HARQ process number
- repetition 最终配置
- 最终 RAN4 Tx/Rx RF requirements
- final sensitivity / ACLR / EVM / emission mask
- 专门面向 6GR InF 的最终传播模型

这些参数应分三类处理：

1. **结构已确定、数值未确定**：参数化 + sensitivity analysis。
2. **Stage-3 / RF 实现细节**：系统级调度论文中不需要建模。
3. **R16 特有但 6GR 没有继承依据的机制**：删除或降为 candidate baseline。

---

## 8. 为什么当前 Rel-20 已经足够形成“可计算闭环”

对于一篇调度 / 强化学习论文，最低需要：

\[
	ext{Environment}
+
	ext{Resource}
+
	ext{State}
+
	ext{Action}
+
	ext{Transition}
+
	ext{Constraint}
+
	ext{Objective}
\]

当前已经可以分别定义为：

### Environment
\[
	ext{Rel-20 Indoor Factory}
\]

### Resource
\[
RB	imes OFDM\ symbol
\]

### State
\[
\{
buffer,\ delay,\ channel,\ load,\ success/failure
\}
\]

### Action
\[
\{
CG,\ RB,\ start\ time,\ MCS,\ TBS
\}
\]

### Transition
\[
traffic\ arrival

ightarrow
scheduling

ightarrow
channel\ transmission

ightarrow
success/failure
\]

### Constraint
\[
D_m^{6GR}\le1ms
\]

\[
P_m^{succ}\ge1-10^{-5}
\]

\[
D_m^{6GR}+D_m^{TSN}\le T_m^D
\]

### Objective
例如：

\[
\max
\sum_t
N_t^{succ}
\]

或者：

\[
\min
\sum_m
\mathbf 1
\left[
D_m>T_m^D

ight]
\]

因此，从优化问题的数学意义上：

\[
oxed{	ext{模型已经闭合}}
\]

当前缺失的是实现级细节，而不是决定研究问题是否成立的基础结构。

---

## 9. 推荐的新系统模型

推荐将原系统：

\[
Device

ightarrow
gNB

ightarrow
TSN\ Gateway

ightarrow
TSN
\]

改为：

\[
6G\ UE/AGV/Robot

ightarrow
aNB

ightarrow
6G/TSN\ Integration

ightarrow
PSFP

ightarrow
CQF

ightarrow
TSN

ightarrow
Industrial\ Controller
\]

RAN3 已明确 6G RAN 由 aNB logical nodes 组成，并通过 Xa / Na 等接口连接。

对于工业园区研究，可优先采用 **non-centralized deployment**，即完整 protocol stack 在 aNB 侧，原因是：

- 更适合企业/工业私网
- 更容易与本地 TSN gateway 耦合
- 不需要把核心网时延引入主问题
- 与原论文“BS 接 TSN gateway”的结构相近

---

## 10. 推荐的新无线侧数学模型

### 10.1 无线时延

\[
D_m^{6GR}
=
D_m^{queue}
+
D_m^{sched}
+
D_m^{tx}
+
D_m^{retx}
\]

### 10.2 成功概率

\[
P_m^{succ}
=
1-BLER(\gamma_m,MCS_m)
\]

并满足：

\[
P_m^{succ}\ge1-10^{-5}
\]

### 10.3 端到端约束

\[
D_m^{6GR}
+
D_m^{TSN}
\le
T_m^D
\]

### 10.4 调度动作

\[
a_i(t)=
\{
N_i^{RB},
t_i^{start},
MCS_i,
TBS_i,
A_i^{CG}
\}
\]

### 10.5 状态

\[
S_t=
\{
B_t,
D_t,
L_t,
\Gamma_t,
N_t^{suc},
N_t^{fail},
S_t^{E2E}
\}
\]

其中 \(S_t^{E2E}\) 表示 flow slack / remaining deadline。

---

## 11. 建议的研究创新结构

单纯“R16 → R20 参数迁移”不足以构成强创新。

真正应形成三层贡献：

### 第一层：建模创新

建立基于 Rel-20 6GR Indoor Factory、aNB、multi-CG、flexible PUSCH 和 HRLLC 约束的 6G-TSN 上行联合流模型。

### 第二层：方法创新

提出面向端到端 deadline / reliability 的 dynamic multi-CG cross-domain scheduling。

### 第三层：机制分析

对比：

\[
R16\ 5G	ext{-}TSN
\]

与：

\[
Rel	ext{-}20\ 6GR	ext{-}TSN
\]

在不同 traffic load、flow deadline、reliability、device density、AGV mobility、CG number、bandwidth / RB budget 下的性能差异。

---

## 12. “标准事实 / Evaluation Assumption / 论文假设”必须分层写

### A. Rel-20 已明确 / 已支持

例如：

- Indoor Factory
- 4/7/30 GHz candidate deployment frequencies
- 10 ms frame
- 1 ms subframe
- 14-symbol slot
- 12 subcarriers/RB
- CP-OFDM / DFT-s-OFDM
- dynamic grant
- configured grant
- multi-CG capability direction
- asynchronous adaptive HARQ
- buffer/delay status
- aNB
- HRLLC 1 ms
- InF \(1-10^{-5}\) reliability

### B. Rel-20 study/evaluation assumptions

例如：

- 100 MHz simulation bandwidth
- 23 dBm UE Tx power
- particular RB allocations
- CDL-A/C/D
- particular antenna configurations
- particular BLER evaluation setup

论文写法应是：

> Following the Rel-20 6GR evaluation assumptions...

而不是：

> 6G standard defines...

### C. 仍然 FFS / 未确定

例如：

- exact HARQ RTT
- final CG signaling
- exact PUSCH FD granularity
- final RF receiver requirement

### D. 论文自定义假设

例如：

- traffic arrival distribution
- HARQ timing parameter
- number of CGs
- TSN topology
- queue length
- RL reward weight
- training hyperparameters

---

## 13. 后续迁移实施路线

### 阶段 1：复现原论文

至少复现 1–2 个关键趋势：

- successful flows vs number of devices
- proposed vs baseline
- deadline / traffic load 敏感性

### 阶段 2：先做“最小 Rel-20 模型”

第一版只包含：

- InF-DL / InF-DH
- 4 GHz TDD
- 30 kHz SCS
- 10 ms frame
- 14-symbol slot
- 12 subcarriers/RB
- CP-OFDM 或 DFT-s-OFDM
- multi-CG
- flexible PUSCH
- buffer/delay status
- HARQ abstraction
- AoS + PSFP + CQF

### 阶段 3：替换 R16-specific 机制

删除：

- \(\mu=2\)
- 60 kHz
- 7-symbol mini-slot
- 125 μs TTI
- CTU
- GF-NOMA 主模型
- SIC 主模型
- fixed -3 dB threshold
- fixed 4-slot RTT

替换为：

- 30 kHz @ 4 GHz TDD
- RB × symbol
- flexible PUSCH
- multi-CG
- MCS/BLER
- parameterized HARQ

### 阶段 4：重构 CMA-PPO

重新设计 state / action / reward，重点让算法具备：

\[
	ext{6GR service awareness}
+
	ext{TSN remaining slack awareness}
\]

### 阶段 5：构建 R16 / Rel-20 对照实验

至少包含：

1. 原始 R16 baseline
2. R20 static CG
3. R20 dynamic multi-CG
4. R20 + deadline-aware scheduling
5. R20 + proposed CMA-PPO

并加入必要消融实验。

---

## 14. 当前课题风险与控制策略

### 风险一：Rel-20仍在变化

论文中明确版本：

> Based on 3GPP Rel-20 6G Radio Study, TR 38.760-1 V0.5.0 / TR 38.760-2 V0.2.0 / TR 38.760-3 V0.6.0 ...

避免写成：

> based on the finalized 6G standard.

### 风险二：只是“标准换皮”

研究贡献必须围绕：

- multi-CG dynamic action space
- service/delay aware state
- E2E slack
- radio-TSN cross-domain scheduling

### 风险三：模型过度复杂

第一阶段不要同时加入：

- ISAC
- NTN
- AI-native PHY
- energy efficiency
- digital twin
- computing offloading

主线保持：

\[
oxed{
	ext{6GR deterministic uplink}
+
	ext{TSN}
+
	ext{cross-domain scheduling}
}
\]

### 风险四：未来协议更新导致参数变化

把尚未冻结参数设计成：

\[
	heta\in[	heta_{min},	heta_{max}]
\]

并做 sensitivity analysis。

---

## 15. 当前最推荐的迁移主线

将原论文：

\[
oxed{
R16\ NR
+
MCG	ext{-}GF	ext{-}NOMA
+
AoS
+
CQF
+
CMA	ext{-}PPO
}
\]

迁移为：

\[
oxed{
Rel	ext{-}20\ 6GR
+
Multi	ext{-}CG
+
Flexible\ PUSCH
+
HRLLC
+
AoS
+
CQF
+
Deadline	ext{-}aware\ CMA	ext{-}PPO
}
\]

其中：

- **MCG 思想保留**
- **GF-NOMA / CTU / SIC 主模型删除或降为 baseline**
- **PUSCH time-frequency allocation 重构**
- **HRLLC latency/reliability 加入正式约束**
- **RL state/action/reward 重构**
- **TSN侧基本保留**
- **无线—TSN联合程度进一步增强**

---

## 16. 最终判断

当前 Rel-20 报告已经足够支撑本课题进入：

- 开题
- 数学建模
- 仿真环境搭建
- 强化学习算法重构
- R16 / R20 对比实验

原因不是“协议已经冻结”，而是：

\[
oxed{
	ext{系统级研究所需的关键结构已经充分，
而尚未确定的内容主要属于 Stage-3 / RF实现细节或可参数化的不确定量。}
}
\]

因此后续不应继续停留在“R20够不够”的问题上，而应正式进入：

\[
oxed{
	ext{原论文逐公式迁移}

ightarrow
	ext{新优化问题定义}

ightarrow
	ext{新RL状态/动作/奖励设计}

ightarrow
	ext{仿真验证}
}
\]

下一阶段最优先的工作，是对原论文 **Section III System Model + Section IV/V Scheduling/Optimization** 逐式建立：

> **原公式 → 保留 / 删除 / Rel-20 替换 / 新增约束 → 新公式**

的迁移矩阵，并据此形成完整的 Towards 6G-TSN 数学模型。

---

## 17. 后续迁移工作检查表

- [ ] 复现原论文至少 1–2 个核心结果
- [ ] 确定 InF 子场景（优先 InF-DL 或 InF-DH）
- [ ] 确定主频段（建议 4 GHz TDD）
- [ ] 确定 30 kHz SCS / 14-symbol slot / 12 subcarriers-RB
- [ ] 删除 7-symbol mini-slot / 125 μs TTI
- [ ] 删除 CTU 作为主资源单位
- [ ] 决定 NOMA 是否仅保留为 baseline
- [ ] 建立 multi-CG 数据结构
- [ ] 建立 flexible PUSCH time-frequency allocation
- [ ] 建立 MCS-BLER link abstraction
- [ ] HARQ timing 参数化
- [ ] 构建 \(D_m^{6GR}\)
- [ ] 构建 \(D_m^{6GR}+D_m^{TSN}\)
- [ ] 加入 HRLLC latency/reliability constraints
- [ ] 重构 PPO state
- [ ] 重构 PPO action
- [ ] 重构 reward
- [ ] 建立 R16 vs Rel-20 baseline
- [ ] 设计消融实验
- [ ] 对未冻结参数做敏感性分析
- [ ] 论文中严格区分 standard / study assumption / research assumption

---

## 18. 参考依据

1. 3GPP TR 38.914 V20.0.0, *Study on 6G Scenarios and Requirements*, Release 20.
2. 3GPP TR 38.760-1 V0.5.0, *Study on 6G Radio; RAN1 Aspects*, Release 20.
3. 3GPP TR 38.760-2 V0.2.0, *Study on 6G Radio Access Technology; RAN2 Part*, Release 20.
4. 3GPP TR 38.760-3 V0.6.0, *Study on 6G Radio RAN3 aspects*, Release 20.
5. 3GPP TR 38.760-4 V0.0.1, *Study on 6G Radio; RAN4 Aspects*, Release 20.
6. Jian Zhao et al., *A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems*, IEEE Transactions on Cognitive Communications and Networking, 2026.

---

> **一句话总结：**  
> 当前 Rel-20 已经足够让你把原论文的“R16 5G-TSN 调度模型”升级成一套严谨的“Rel-20 6GR-oriented 6G-TSN 调度模型”；真正要做的不是逐参数替换，而是以 Rel-20 已明确的 frame/PUSCH/multi-CG/QoS/RAN 结构为基础，重构无线侧资源模型和调度问题，同时把尚未冻结的部分参数化处理。
