# 阶段1：模型边界冻结

初次冻结：2026-09-30；G2数值范围复核：2026-10-01。依据：当前总方案§6.1、§8～9和八阶段计划G1。此文件冻结对象与含义；尚未知的数值不视为已经确定。

## 1. 首版范围

- 单aNB、InF-DL研究子场景。InF-DL由原深度报告候选DL/DH中选择，TR38.914 §4.13定义密集低基站场景；首版采用参数化TB Bernoulli服务概率分支；真实几何/信道曲线暂缓至G2后，不作物理链路KPI验证。
- around 4 GHz、TDD、30 kHz、normal CP，沿用RAN1 V0.5.0 §5.2的NR结构起点；选定一个评价研究配置，不代表所有6G场景。
- Configured-grant类显式服务机会。每机会包含时间窗口、RB集合及可服务数据量来源；首版不采用随机CTU/SIC/旧GB补偿。多配置激活、dynamic grant信令与共享竞争接入暂缓。
- 无线成功接收、转送、网关入队、CQF释放与应用完成分开。不能由aNB非集中式架构推出转送或核心网时延为零。
- CQF周期服务为研究抽象，继承原期限协调对象；不更改标准桥接接口，不声称完整IEEE合规实现。

## 2. 业务与资源合同

保留FlowType/FlowConfig及1/2/5 ms应用期限。一个流可生成多个报文；每报文唯一packet_id、size、生成时间及绝对期限。应用payload、L2 PDU与无线TB大小分别记录。首版仅选择一个1 ms期限流：TR38.914示例的20 byte应用payload + 12 byte抽象无线开销 = 32 byte L2 PDU；不作为三类应用的统一payload。业务周期4 ms取C-FAST文献范围下端，单流/相位零/无抖动为明示研究选择。

业务周期不等于deadline；Beta/Poisson只描述到达方式，不代表真实工业周期配置。批服务容量、缓存容量、link bit rate分别定义。RB×symbol表示物理资源，不直接等同“可服务几包”；缺少容量换算时禁止启动模型。

## 3. 信息权限

无线侧策略可用：已生成但未完成的本地报文、已到达的报告、已公开资源机会和已返回确认。未来信道结果、未报告的背景入队、真实下游完成状态不可作为在线决策输入。

评估器可记录全事件用于指标；oracle仅单列参考。未来RL critic若使用额外训练信息，应在阶段6登记并保持baseline同权限。虚拟队列与校准信息尚不进入基础模型。

## 4. 空口成功与重传

无线服务成功需明确定义在解码、重组和L2/3交付的哪一层。当前无可执行6GR MCS–BLER表，不能以−3 dB或固定成功率冒充标准模型。

确认触发再尝试与预配置盲重复不同。先定义feedback_ready和next_available_opportunity；G2首版为最多2次尝试、iid TB PER 0.1、可靠反馈且无软合并。解码/反馈/UE准备/转送值、来源与适用条件见study_profile及STAGE3_MANUAL_VERIFICATION；原G2_BASELINE_ASSUMPTIONS为历史来源，旧UE推导已被勘误。max_attempts=2为上限；V2非均匀日历下两条允许交付路径分别.625/1ms，仍由完整期限检查批准；gNB处理和ACK时长是研究假设，不套用旧4槽常数。

## 5. 完成与评价

主要指标：所有已生成报文中，t_app_complete≤deadline_abs的比例。成功条件时延、无线失败、溢出、过期、episode尾部未完成分别列出。实际完成与理论可达判断不得混用。

未完成报文在清空期继续处理至完成或明确失期；不能从分母删除。无限服务尾部也不能使已超过deadline的报文重新变成按期成功。

## 6. 继承与暂缓

继承：业务类别/期限、通用队列概念、CQF服务对象、指标思路及后续可参考的PPO优化主体。代码组件只有接口与时间含义一致后才复用。

暂缓：多CG激活优化、动态MCS/CQI/TBS联合动作、全协议HARQ、全多小区信道、完整gPTP、最终6G桥接接口、虚拟队列与反馈权重、独立分析创新。

## 7. G1验收及G2进入边界

本文件与EVENT_CONTRACT明确了对象、事件、信息及排除项。阶段2只能填入可核查数值或有来源动机的明示研究假设。资源日历、容量与误码、确认/转送、业务周期和观测误差未闭合时，不进入阶段3～6的正式模型与RL实现。

## 8. 当前G2联合闭合V2范围

仍单流20byte/period4ms/phase0/deadline1ms，理想同步/无背景/抖动。首版采用已发布scheduled/configured服务日历抽象，**不宣称一条完整single-CG RRC配置自动产生非均匀窗口**；动态grant等待优化、多CG激活动作仍暂缓。NR支持的mappingB S7/L2和S5/L2分别在slot0/slot1，1ms重复；common all-flexible上局部收发计划，预公开初传分配，解码后可靠反馈/重授权，不读取未来无线结果。

type1单符号/1CDM group首符号有6dataRE，d2,1=1。nr_preparation_bound_ms=7124ticks是有条件标准能力预算；应用/重试ue_preparation_ms=7124另标research_assumption，每次均应用，不称CG/6G通用实测延迟。typed无额外切换/UCI/TA等条件见配置及G2_RECLOSURE_ASSUMPTIONS_V2。原G2_BASELINE_ASSUMPTIONS V1仅留历史，被V2资源/准备映射替代。

12PRB/2symbol的RE-budget保持原研究近似，明示>=25%容量规划余量，1包/TB、94bit spare；不替换精确TBS或校准BLER。p=.1压力参数不变，未交付/迟交付不算1ms按期；.99仅是iid+两条合法成功路径下计算，非HRLLC达标。
CQF仍每轮转buffer1包、gate1包/cycle、125us、100Mbps、84byte线速占用。首传.625ms、一次重传1ms，最终余量0；入队严格余量39.0625us，0 buffer空位。只限所选同步范围，不是任意抖动保证。
当前能否继续必须以G2/G3最新凭证决定；独立手算报告是阶段3证据，G4才实现事件/策略。
