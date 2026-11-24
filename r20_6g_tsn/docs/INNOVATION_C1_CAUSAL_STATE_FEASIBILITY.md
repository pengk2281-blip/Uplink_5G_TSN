# C1：跨域因果状态与决策可辨识性

状态：候选设计，未认证原创；不修改observer、H或exact O。

## 需要证明什么

限定任务为冻结模型中的合法动作、H、四机会H/EDF续策略的联合O评价，不将任务升级为全局最优或任意arrival下的完整Markov状态。

以合法公开历史h为输入、摘要φ(h)为输出，候选充分性要求：若φ(h)=φ(h')，在身份/动作一致映射下，两历史具有相同合法动作集合、相同H，且每个动作在冻结续策略下具有相同终端联合结果分布或至少相同所声明的O/G。保留均值、保留分布、保留最优动作是三种不同要求，必须分别说明。未来未知激活、真实磁带、未释放报告不能成为φ字段。

若只证明均值O充分，不得据此声称非线性合同风险充分；若只保留teacher的贪心动作，不得声称保留所有策略价值。状态抽象的一般框架已有[Li等研究](https://thomasjwalsh.net/pub/aima06Towards.pdf)，近似行为界已有[Abel等研究](https://proceedings.mlr.press/v48/abel16.html)。候选原创必须落在具体的因果字段、可删减条件或专属误差性质上。

## 已核查的结构

`structured_rl/observer.py`公开packet generation/deadline/ready/attempts/feedback_pending/acknowledged，合同Z/Y、N/M/U、已释放watermark及接收状态。报告按固定区间释放；未来磁带和接收器未报告真值不可访问。

`research/stage8c4g/exact.py`在机会不重叠、反馈及时完成、限定radio入口、候选/active数量有上限的条件下计算。未来known packet的eligible机会、retry路径、deadline和已报告接收状态影响结果；局部队列数或H=(now,skip)两个等级一般不足以还原所有机会位置。

后一句是结构依赖提示，**不是已构造的自然反例**。若在当前合法日历范围内这些字段完全冗余，候选应失败。当前CQF重叠排除尤其重要，不能用被模型禁止的背景冲突证明当前表示不足。

## 可以先给出的限定充分性论证

对不使用诊断override的冻结calculate，可构造摘要：公共model/settings及当前资源；flow身份与合同survival/period；已知packet身份、owner、payload、deadline、attempts、ready、acknowledged、predicted_delivery、pending和route；公开time_opportunity_safe及已报告first_missed_deadline；当前候选身份。计算G再加入Z/Y，精确tie-break再保留packet deadline/ID。派生的公共机会表、eligible/retry表和time mask可以无损替代其原始字段，但不能只保留H两个等级。

证明路径如下：相同摘要得到相同packet过滤、所有者和当前root；相同公共日历得到相同delivery/nextready/eligible/retry；相同初始状态得到相同H和protected集合；相同deadline/ID得到同一续动作；每次成功/失败转移与概率相同；终端X和安全U相同。由剩余机会数归纳，所有根动作的X/U、ΔX/ΔU相同；再以相同Z/Y合同收缩得到相同G及标签。前提包括相同合法域、确定身份映射、相同代码/settings，以及time mask的合法生成。

这证明的是**对当前计算函数的一种充分输入因子化**，并未证明摘要最小、状态转移Markov、长期最优、比既有完整摘要新增信息或原创。该论证甚至提示：若充分最近邻可保留同一字段，建模创新可能只能落在专属压缩/边界性质，不能预设存在“额外信息”。本轮没有运行等价性枚举，仍需逐字段复核和见证。

## 比较摘要与最强反例

依次比较：简单积压；完整deadline/attempt/ready及公开日历摘要；上述摘要加已报告接收状态与合同统计；现有完整公开observer。比较同时报告字段语义、精度、存储量、因果权限。完整最近邻不是刻意删字段的弱对照；信息维数相同也不等于信息量相同。

最小证据是可达h,h'及两项核查：被比较摘要精确相同；对应动作合法性或同目标同续策略评价精确不同。仅“相同积压，不同deadline”只能否定积压摘要。若加入已有ready/phase/watermark就恢复等价，不能称新增信息。

必要性与充分性分开：删除字段构造见证只能说明该比较条件下不能删除；完整充分性需要对冻结转移和终端函数进行归纳，包括精确tie-break。未来session长度未知的两种历史具有相同公开状态但不同终点可恢复性，反驳的是无限未来保证，不是当前四机会O正确性。

E2的74条候选全部为teacher等价动作，不是本候选的见证。E1精确输入无冲突也不能取代归纳证明。

## 接受与停止

- 进入后续有限验证设计：至少一个协议合法、非人为删除充分信息的解析见证；目标与信息条件明确；能写出充分性证明的具体归纳步骤。
- 原创性候选：还需逐字段核对最近邻，证明有未覆盖性质；有限观测的零冲突或一个应用反例不够。
- 停止独立新增信息主张：已有充分摘要可等价表达全部差异；见证依赖未来真值/被禁止的重叠；只能对刻意弱化摘要取胜。

当前结论：已给出当前冻结O函数的有限充分输入论证；额外可辨识信息、不可删减性、全局最小状态和完整Markov充分均未证明。无新环境重放授权或执行。

原证据：[模型边界](MODEL_BOUNDARY.md)、[E1任务与结果](EXPERIMENT_FIRST_INNOVATION_TASKS.md)、[贡献矩阵](../artifacts/innovation_behavior_risk/contribution_matrix.json)。
