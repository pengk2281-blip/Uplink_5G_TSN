# 异构约束向量：有限可行域、冲突与债务来源

2026-10-04；Stage8C-2，只做数学与精确控制，不改Z、不融合C1+C2进入RL。G1～G7=true、G8=false。

## 1. 业务合同决定向量，不能为了复杂化加队列

Class A为来源明确的周期motion-control业务，研究平均miss合同与通信service时间型availability合同，状态`(Z_avg,Y_time,d_first,o,s_out,b)`，其中d_first/剩余S用于进入DOWN前的预防，s_out只表示DOWN后的时长。Class B为一般周期实时研究流，只约定平均miss合同，状态`Z_avg`。Class B不声称是“标准所有工业业务无需survival”。

`Z^+=[Z+M−εN]^+`（packet debt）；`Y_time^+=[Y_time+U−η_timeΔ]^+`（time debt）。`b/s_out`是短期接收状态、不是VQ；joint service region是可行控制状态、不是VQ；同一flow并行记录两个约束不等于两个指标要加成一项reward。

## 2. 明确冲突反例

当前两个已准备20B包A/B只能用一个冻结UL机会7688，交付19200。A deadline19200，B deadline30720。A此前首次miss deadline−42240，S61440；因此当前A交付恰好在survival边界阻止DOWN，若失期则从19201到窗口终点30720不可用，共11519ticks。历史参数来自一个已发生miss，是反例条件，不是未来arrival。

平均债务共同目标权重A=1、B=2会选B；最小化A在此窗口的不可用时长会选A。p=.1：

| 动作 | E M_A（包） | E M_B（包） | E U_A（ticks） | E总按期包 |
|---|---:|---:|---:|---:|
| 发A | .1 | 1 | 1151.9 | .9 |
| 发B | 1 | .1 | 11519 | .9 |
| idle | 1 | 1 | 11519 | 0 |

精确Bellman分别得到平均目标选B、availability目标选A。**同吞吐不代表同合同表现**。即时b/s_out与长期Y需要分开：即使Y尚为0，当前run临界状态也有风险；仅“Y大者优先”会延迟保护。

这证明冲突有业务意义，**不证明新vector VQ不可被现有CMDP、lexicographic survival-first或适当加权exact DP处理**。当前单例简单边界保护就可选A，不能以此认证新算法或RL必要性。

## 3. 单位与控制律

禁止比较`Z=1包`和`Y=10000ticks`然后取“较大者”。可以使用：

- lexicographic合同，明确哪个约束必须先保证；
- 以时间/包各自合同尺度归一化后形成研究偏好，但比例必须预登记；
- ε-constraint/Pareto：最大化收益，同时限定分别维度的违约预算；
- 明确单位的拉格朗日乘子，使`λ_M M+λ_U U`同为目标单位。

本轮不选系数、不搜索权重，不用单位归一化伪造“VQ有效”。Exact DP可以比较多个**已明确的目标**，不能自动替研究者决定业务偏好。

## 4. 有限约束可行域

对完整当前状态ξ、已知包与固定窗口W，定义因果策略集合Π_W。令

\[
\mathcal V_W(\xi)=\operatorname{conv}\{\mathbb E_\pi(M_1,\ldots,M_F,U_A,\ldots):\pi\in\Pi_W\}.
\]

各坐标保留单位。有限预算可满足集合

\[
\mathcal B_W^{feasible}=\{\mathbf b:\exists\mathbf v\in\mathcal V_W,\ \mathbf v\le\mathbf b\}.
\]

这是**窗口期望违约budget区域**，不等于pathwise每包保证、stationary capacity region或完整VQ稳定性区域。全局时间合同还需跨窗口更新、arrival/report模型与可行性/松弛条件。

上例若两流都要求本窗口M≤.1，总miss预算≤.2，但最小E总miss1.1，任何混合随机策略都不可能满足。不能由单窗口不可行直接推长期不可行；必须评估后续可补偿机会或证明重复结构上限。

另有更强的独立业务可行性结果：C2 review的stationary iid motion-control模型即使每更新均有两attempt、无竞争，time不可用下界8.14359×10^-5超过标准实例10^-6。它已考虑无限更新的几何run，不能与单窗口反例混称。

## 5. 同信息对照要求

Z、EWMA、cumulative控制器都必须获得相同当前b/s_out、已知资源和因果feedback；不能只给新方法service/outage信息。在上述time冲突里，同信息风险保护可使三者都选A，这部分收益来自业务状态与合同，而非VQ编码优越性。

C1中静态LDF/DBP与exact DP具有同样current packet/calendar/feedback知识，区别是是否优化后续条件机会树。完整finite-horizon drift DP必须保留为强对照，不能只选弱debt排序。

## 6. Feasibility-aware VQ概念筛选

科学必要性成立：对不可满足SLA，增长债务不提供凭空资源。需区分admission、重协商/拒绝与调度优化。但**capacity region+debt admission长期已有**：Hou/Kumar已有所有用户子集可行条件，Fountoulakis具有slackness/CMDP及债务稳定论证。

因此不提出独立新C4、不包装“知道不可行”本身为原创。可能研究空间是当前整数feedback/retry/CQF业务合同区域的可计算界/适配，不是通用admission概念。不得自动下调SLA、删miss或重置Z。

## 7. Debt provenance：只作为诊断，暂不分裂债务

建议保留非互斥标签：调度反事实差异、已报告无线失败、共同容量不足、survival burst后果、CQF相位约束。

- 无线失败可在反馈后观察；它可能同时伴随错失retry机会。
- timing不可达可由当时已知日历计算；只证明已错过后不可达，不证明之前无人能避免。
- resource-infeasible必须声明当前集合/时间窗口/随机或期望目标，不是单包H失败。
- scheduler-controllable需要同信息替代策略的因果对照；实际未来outcome只能用于离线归因，不可喂入actor。
- burst是历史形态/业务后果，非互斥“根因”；CQF与radio等待、调度和retry可以共同导致同一次miss。

相同Z=5但不同历史根因不必要求不同动作：如果当前可观测可服务状态和转移规律相同，最优未来控制也可能相同。只有原因对应**可用而不同的预测模型/控制动作**才有额外控制信息。当前iid无线与固定CQF没有证据支持独立provenance vector VQ。

**暂缓`Z_resource/Z_stochastic/Z_survival`。** 将一个miss分摊多条债务会改变原SLA预算并可能重复计数；缺少互斥定义、报告接口和反事实识别依据时，不能由名称直接实现。

## 8. 候选淘汰/保留

| 候选 | 业务/数学证据 | 控制证据 | 文献/物理阻塞 | 8C-3 |
|---|---|---|---|---|
| C1联合机会条件化控制 | 已闭合局部与联合的差异 | 本轮静态LDF/DBP共同目标严格落后DP；G4差0 | 完整finite-horizon drift可直接处理，新增低复杂度律/界尚未提出；两近邻全文未闭合 | 暂不准入新的主创新；最近实现候选 |
| C2-A计数存活债务 | 是独立更新级合同 | run保护有意义 | count不等于timeavailability，η_count未知，burst/DBP高度已有 | 淘汰为**主工业availability合同**，保留诊断/对照 |
| C2-T时间不可用债务 | 标准语义、η_time换算闭合 | 同count不同时间反例成立 | 递推属通用VQ；冻结无线不满足所选标准目标；报告接口/最近邻差异未闭合 | 保留建模候选，不准入新算法 |
| heterogeneous vector VQ | 异构合同自然产生多维状态 | 同吞吐不同SLA冲突、有限budget不可行 | 当前反例简单风险规则/标准CMDP可解，尚无不可替代控制律 | 继续理论筛选 |
| C4 feasibility/provenance | 可行性诊断必要 | 原因控制价值未证明 | admission已有；标签不可互斥归因 | 不提出新主候选 |

## 9. 后续边界

本轮仍停留8C-2，不选择RL。标题《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》保留**working title**，不是已完成创新承诺。

第二创新点目前只能作为研究目标：**面向混合业务的平均deadline与服务存活合同，研究联合服务机会条件化的虚拟队列约束控制。** 不能写“提出全新vector VQ并证明优于经典debt scheduling”。

进入8C-3前最具体任务：补齐合法全文；以强finite-horizon drift为对照，推导一个有结构理由和近邻差异的有限窗口近似/分析界；业务time合同先做可行性与receiver report权限登记。RL只有在多流区域/控制状态复杂度与简单规则误差被量化后再选择。没有新checkpoint、episode、seed或参数搜索。
