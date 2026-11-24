# G2联合闭合V2：首版参数与验收决策

日期2026-10-01。当前数值以study_profile.json的single_periodic_UL_CQF_1ms_v2为准。V1.0曾通过、后经G3发现条件错误撤回；其文档/配置/凭证完整在artifacts/stage3/frozen_G2和artifacts/reclosure_v2/entry。旧0.5/1ms账本不代表当前证书。

## 1. 修正与来源分类

错误d2,1=0不能在首符号含数据时使用。现明确type1、single-symbol DMRS、1个CDM group without data、mappingB，首符号6dataRE，d2,1=1。
NR标准能力条件预算nr_preparation_bound_ms=(5.5+1)*1096/30720=7124/30720ms标standard_derived，TS38.214 §6.4/Table6.4-2。UE capability2须enable；无额外切换/共享频谱/UCI/TA的条件显式typed配置。
ue_preparation_ms同值标research_assumption，模型reuse_nr_capability_bound_per_attempt：从生成/抽象反馈后计同一能力预算。不是所有CG/Rel20/6G固定实测时延，不能靠贴研究标签低于该复用下界。
当前18项source_id，新增[STUDY_G2_RECLOSURE_2 V2.0](G2_RECLOSURE_ASSUMPTIONS_V2.md)，旧标准/假设V1原件哈希保留。

## 2. 联合候选与最终选择

详见[六组候选表及独立推导](STAGE3_MANUAL_VERIFICATION.md)§3及artifacts/reclosure_v2/candidate_comparison.json：
A：1ms、旧6–7日历、最多1次尝试；首传1ms，按期1-p，容量2bit余量。
B0：均匀7–8；首传.625，重传1.125ms，拒绝。
B1：slot0 7–8/slot1 5–6、9PRB；.625/1ms可行，但容量仅2bit。
**推荐B2：非均匀7–8/5–6、12PRB、最多一次反馈重传；.625/1ms。**
C1：1.5ms无当前业务类别依据，不接受；C2：原另一应用类别2ms可运行，但不修改本1ms核心流。

业务20byte/4ms/phase0/1ms不变；CQF125us/phase0/100Mbps/每buffer1包/gate1包不变。decode1096、feedback2192、forward1536、prep7124ticks不压缩。
最早首传S7因7124已经错过S6；反馈重准备ready20292已错过slot1 S4，所以S5为最早完整边界。没有做6G超短slot或deadline放宽。固定参数下1ms仍是该最早链的完成时刻，0最终余量被明确保留为风险。

## 3. 当前输入、来源、理由和敏感性

| 输入/模型 | V2固定值 | 类型/依据 | 理由/敏感性 |
|---|---|---|---|
| packet/period/deadline | 20byte/4ms/1ms | TR38.914例值/C-FAST/原论文类别 | 保留核心业务，不能无理由放宽 |
| UL日历 | [7688,9880)、[20856,23048)，1ms重复 | research_assumption/V2，NR合法S7/L2和S5/L2 | 初传/重试各选ready后的首个完整符号，任意变更重验 |
| 日历spacing | explicit_nonuniform，nominal mean .5ms | research_assumption/V2 | 间隔13168/17552ticks，所有等待按完整日历求 |
| TDD方向 | slot0 UL7–8/DL10–11；slot1 UL5–6/DL8–9 | research_assumption/V2；TS38.213 §11.1 | common all-flexible，局部计划非静态RRC slot-format |
| PRB/余量准则 | 12 / >=25%PDUbit信息余量 | research_assumption/V2 | 最小满足准则整数：11预算319<320、12预算350；不据此改BLER |
| MCS/Qm/R/CRC | 12/4/434/1024/16bit | NR有条件组件 | 未改编码，RE预算不是精确TBS |
| DMRS显式条件 | mappingB/type1/1symbol/1CDM group/首符号mixed | research_assumption组件选择，6RE有条件推导 | 额外开销需新记录，不允许假称DMRS-only |
| NR能力预算 | 7124ticks | standard_derived/TS38.214 §6.4 | 条件typed，capability2 enable、DL/UL30kHz、no-extra-delay |
| 应用准备模型 | 每次reuse7124ticks | research_assumption/V2 | 初传/反馈后同预算，>=NR bound，不称实测 |
| TB失败 | 参数p=.1，iid，max_attempts2 | research_assumption/V2 | 压力点非真实UL校准；p范围1e-5/.001/.01/.1/.2，不为修时延下降 |
| decode/feedback/forward | 1096/2192/1536ticks | research_assumption/V1保留 | 不压缩处理；反馈在decode后起算 |
| CQF | 125us/phase0/100Mbps/84byte wire/1包 | legacy周期与有线研究选择 | 原件和数值不变，新入口相位/突发重新核验 |
| 观测/背景/jitter | 完美允许观测、无背景/抖动 | research_assumption/V1保留 | 非任意同步误差硬保证，后续共同敏感性 |

11个新增mandatory记录仅显式化条件/量纲，当前81字段，70 selected、11 deferred_after_G2。所有值、单位、source_id、版本、条款、assumption_reason、sensitivity_range、fixed_in_baseline在配置逐项保留。
其他已继承边界、架构、NR基础单位以及暂缓物理/RL分支不重复补数值。

## 4. 容量与可靠性

12PRB→288RE→216dataRE→864codedbit→366.1875info→floor366−CRC16=350bit，32bytePDU256bit，1包，94bit余量。NR TBS诊断368bit（CRC前），比研究扣CRC预算多18bit，均1包；不更换模型。
无线2000机会/s，业务250pkt/s，平均275/最坏500attempt/s；CQF8000pkt/s。最小入口间隔428.645833us>2C250us，每周期最多1包，峰值每buffer1包、空位0。容量增大到可聚合2包的资源必须重新检查突发，不能只比平均。

分别记无线单次成功率1-p、所有生成包的按期率P(complete<=deadline)、有限尝试最终交付率和未交付概率。两条允许路径均按期且iid时前者.9、后两者.99；失期/未完成不移除分母，晚重传不计1ms成功。不是HRLLC达标。
A只允许1次时按期.9，不能计算p^2。p是可替换坐标，不是由DL CQI得到UL真值，不通过调p解决deadline。

## 5. 新G2验收与必须重跑G3

G2：来源/typed准备条件匹配，标准能力预算与研究应用分别登记，NR合法S/L与CP端点、TDD/反馈/预授权/方向切换不冲突，单机会容量及所选余量成立，首传和所有允许重传完整时序符合注册业务deadline，CQF严格边界/周期突发/buffer/速率成立，来源哈希/G1当前有效/原10源码完整且所有测试通过。
max_attempts1可以通过单次证明，但不能保留一次重传或p^2结论；>1每条允许成功路径均必须合法，不能只找一条1ms路径就验收。
G2重新通过后立即以当前配置执行G3五组独立验证，标准库工作表先存证，后对照当前G2/helper，不能认证旧快照。当前入口/凭证见MIGRATION_PROGRESS和DOCS_EXECUTION_INDEX。

## 6. 风险与后续

首传.625ms，重传1ms，余量0；retry CQF入队余量1200ticks=39.0625us，严格准入，最多1199额外整数ticks。CQF phase或末端处理+1us即失期；不是任意jitter/相位界。
此配置是来源可追溯、内部一致、理想同步的研究起点。G2/G3均有效后才允许阶段4最小事件实现，仍不自动进入baseline/RL/虚拟队列。本轮仅重闭合与独立验证，原R16十源码不改。
