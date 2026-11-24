# Stage 8C-3A：混合流异构VQ研究合同

2026-10-04。题目正式固定为**《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》**。G1～G7=true、G8=false。本文件是新的研究合同，不回写已冻结study profile、83场景、旧算法、checkpoint或历史验收结论。

## 1. C1/C2的角色与业务集合

- C2-T：补足混合业务的约束状态。Class A有平均deadline SLA与时间型communication service availability；Class B只有平均deadline SLA。
- C1：提供联合机会条件，用于判断虚拟债务当前能否通过合法服务转化为约束改善。不另立与VQ无关的DP课题。
- DP只作小规模teacher、regret和复杂度证据。RL作为固定研究主线中的可扩展近似控制器。

| 合同 | Class A：周期控制研究实例 | Class B：一般周期实时研究实例 | 来源/边界 |
|---|---|---|---|
| payload | 20 byte | 20 byte | A：TS22.104V16.5表5.2-1；B：legacy_reused |
| period | 2ms / 61440ticks | 4ms / 122880ticks | A：standard_explicit业务值；B：旧研究配置 |
| deadline | 1ms / 30720ticks | 1ms / 30720ticks | A选值research_assumption；B旧研究值 |
| survival time | 2ms / 61440ticks | 不设survival SLA | A来自同一标准业务行；采用固定周期与及时新报文恢复的研究实例 |
| ε_avg | 0.1 | **0.2** | 均为research_assumption；B是新的异质研究合同，旧ε=.1合同保持不变 |
| η_time_study | **10^-4** | 不适用 | research evaluation target，不是标准要求 |
| 标准η_time | 10^-6，当前冻结无线不可满足 | 不适用 | 由标准availability较宽端推导，保留作不可行性边界 |
| 新VQ | (Z_avg,Y_time) | Z_avg | 不增第三类，不把所有业务状态都命名为VQ |

两流generation phase均0，Class A每2ms、Class B每4ms产生。B的ε=.2不是静默放宽既有任务：这是有共享机会的**新研究合同**，服务见证下B的平均失期率=.19，故留.01预算余量。严格ε=.1的旧B合同不能直接宣称满足此见证；若坚持旧合同，需要另做phase/admission/联合可行性检查。该对齐工况有真实资源竞争，后续所有对照共享合同，不能只给新方法宽松SLA。

业务值引自[TS22.104V16.5](https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/16.05.00_60/ts_122104v160500p.pdf) §3.1、表5.2-1、Annex C.3。它是R16业务来源，不是冻结的Rel-20/6G空口规格，也不是本研究已经达到的性能。

机器合同：`artifacts/stage8c_guidance/mixed_contract.json`。原始无线、CQF、反馈准备时序继续冻结：p=.1、iid、最多两尝试；UL starts 7688/20856ticks；每机会350bit、每PDU256bit；CQF 3840ticks/100Mbps/每buffer1包。

## 2. VQ定义、单位与统计意义

对每个flow，在同一deadline批次全部结果确定后：

\[
g_i=M_i-\epsilon_iN_i,\qquad Z_i^+=[Z_i+g_i]^+ .
\]

N是该批次所有到期生成包，包括未调度、双失败、未交付与late；M是delivery>deadline或未按期交付。等号按期。Z的单位是packet-equivalent debt，不是比例。

Class A另设：

\[
U_i(k)=\int_{[t_k,t_{k+1})}o_i(t)dt,\quad
Y_i^+=[Y_i+U_i(k)-\eta_i\Delta t_k]^+ .
\]

o是communication service DOWN状态，U、Y、Δt单位ticks；不以二值超限事件代替duration。报告/事件时间是integer ticks；债务允许精确Fraction形式的tick-equivalent数值。首次miss的预期deadline记为d_first；survival等号仍允许，DOWN从d_first+S+1tick开始；及时fresh delivery恢复。late旧包不恢复、不撤销miss。应用safe-state、控制重启与晚包接受规则未建模，不能把通信availability说成整个控制系统安全性。

短期业务状态(d_first,DOWN,报告水位)是**receiver status**，不是另一条VQ。它必须保留：Y=0时平均约束债务不自动保护第一次中断。连续miss计数只作诊断，不等同时间availability。

逐项求和得到Z(T)≥ΣM−εΣN与Y(T)≥ΣU−ηΣΔt。若Z/ΣN→0且ΣN→∞，则长期平均miss约束成立；若Y/ΣΔt→0，则时间availability约束成立。这是充分条件关系，**尚未证明任何新RL使这些队列稳定**。未来成功会稀释长期违约比例，但不会撤销已发生业务中断。

## 3. 物理下界与可实现见证

不能把“η大于下界”直接称为可行。保留radio不变，用因果见证：A先发；A首次失败且NACK已报告后第二机会重传；A成功反馈已报告后，B取得第二机会。其他A周期没有B竞争，仍同样first/retry。所有结果都在下一UL之前反馈就绪。

16个完整iid尝试组合在原G4内核精确积分：

- A：P_on-time=.99，L_first=19200ticks(.625ms)，L_retry=30720ticks(1ms)。
- B：P_on-time=.9×.9=.81，平均miss=.19<.20。
- A平均miss=.01<.10；所有生成包在分母，CQF overflow为0。

取T=S=61440ticks，D=30720ticks，q=p²=.01。乐观恢复都在L_min=.625ms的下界为：

\[
\underline\eta=q^2\left[1-(1-q)\frac{D-L_{min}+1}{T}\right]
=8.1435888671875\times10^{-5}.
\]

实际见证中成功update恢复延迟的条件均值：

\[
\bar L=\frac{.9\times19200+.09\times30720}{.99}.
\]

连续k≥2次fresh update失败的stationary起止run频率为(1−q)²q^k，DOWN长度为(k−1)T−(D−L)−1ticks。独立恢复延迟取期望并求几何级数：

\[
\eta_{witness}=q^2\left[1-(1-q)\frac{D-\bar L+1}{T}\right]
=8.3123388671875\times10^{-5}<10^{-4}.
\]

因此当前合同的最小值只确认**下界/可实现上界区间**[8.14359e−5,8.31234e−5]，不冒称已求出全局η_min。研究目标10^-4有明确因果策略见证；它是99.99%研究availability目标，比所引标准宽松100倍。见证假设stationary iid、固定周期、既定恢复规则及无其他CQF背景流；不保证任意phase/过载工况可行，更不保证未来RL满足该目标。

## 4. 因果观察与结算合同

原G1/G4 Scheduler Context不提供真实CQF队列或delivery；离线评估器知道结果不等于actor知道。新研究明确引入**receiver-reported status extension**：

1. receiver在每个3840tick的固定观测区间结算U，按到期顺序结算N/M；deadline等号先完成delivery再判定。
2. 报告带区间[start,end)、已结算packet ID/标签、U、receiver timer；报告release=end+3840ticks。
3. 3840tick报告延迟是research_assumption，假设可靠独立管理报告、不消耗当前UL数据资源。实际报告transport时延/可靠性/开销未知，今后需验证；不是3GPP保证。
4. actor只使用release≤当前tick的完整报告。所有方法具有相同报告、delay和watermark；EWMA/cumulative也收到相同业务timer/H/O。
5. sender按receiver规范顺序重放更新一次。Y不可把多个CQF区间聚合后仅截断一次，否则债务路径会变化；Z也保留原deadline批次顺序。遗漏/重复/未来标签拒绝。
6. 未报告的delivery、DOWN变化、队列状态不能作actor/critic输入。watermark之后如有pending结果，机会推演须使用模型belief或保守不确定区间；禁止拿offline receiver真值填补。
7. actor/critic使用同一已报告信息。训练的真实outcome label只在实际事件/报告发生后结算；后续GAE不等于决策时预知未来。
8. 同一业务跨episode切片携带Z/Y/timer；独立重新初始化业务才显式reset。episode尾部drain并等待合法报告，失期/双失败不从分母消失。

本轮实现的是隔离研究observer/report验证，不向旧Scheduler接口加字段。future-suffix变化在报告前产生完全相同观察；deadline等号、late、duration单位和重复标签等有专门测试。一般pending-report belief控制器尚待8C-3C实现，不能把本轮完全观察小例推广成任意部分观察环境已解决。

## 5. 当前判定

8C-3A已具备：两类正式研究合同、明确Z/Y、研究目标的可行见证、规范的报告/更新规则。没有认证新VQ原创性、稳定性或独立性能。新增业务研究合同与原冻结基线并列，不改变G1～G7或G8状态。
