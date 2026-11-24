# 阶段8：显式虚拟债务成本的小规模合同

2026-10-03。先推导、反事实与测试，再依用户授权仅启动一次小规模多seed试验。旧题目、原R16、G1～G7、旧PPO/checkpoint和83正式场景全部保护。本轮不添加shadow，不修改Z或H，不搜索权重。技术完成不自动开启G8。

## 1. 因果诊断及前提纠正

上一轮L2-Z不是纯state-only：31+4状态外还向候选logit加入Z/(1+Z)。历史置零反事实的argmax变化为40/0/269（seed42/7/19），故“Z完全没进入policy”不成立；更早C已用过Z_before*(M−epsilon*N)的scalar reward惩罚。不能把同式换名作为新机制。

原L2优化目标仍只有总体按期交付。相同吞吐可对应不同流级分布；困难流的边际回报较低时该目标可以牺牲它，吞吐相同的选择也没有公平偏好。mask后多数窗口只有idle或一个候选，历史无法改变这些决策。神经网络可以覆盖有界先验，EWMA/累计统计又常排序相同。因此证据证明的是当前接入和目标未形成稳定增量，不证明Z数学无价值，也未独立识别唯一失败原因。

V0：纯Z-state只提供信息，不强制目标变化；没有该身份的旧48episode checkpoint，旧对照必须标为state+prior。V1：r−ΣZ^-g是既有C的事件级scalar cost，不能作为新发现。V2：债务服务排序/有界先验已存在，能改变动作但不提供优化约束保证。本轮只选择V3：保留真实reward，增加独立、未折扣的约束成本通道，在PPO surrogate中显式最小化。

## 2. 虚拟队列与长期约束：条件关系

以同deadline同flow到期批次q计：g_i(q)=M_i(q)−epsilon_i*N_i(q)，epsilon=.1。

Z_i(q+1)=[Z_i(q)+g_i(q)]^+，初值0、weight1，完全复用既有ACK因果代理ledger。

由逐步不等式累加：Σ_q g_i(q)≤Z_i(Q)−Z_i(0)。若ΣN_i→∞且Z_i(Q)/ΣN_i→0，则limsup ΣM_i/ΣN_i≤epsilon_i。时间率稳定Z_i(T)/T→0只有在该flow到期包率具有正下界时才足够；有限Z、有限episode重置或平均miss≤epsilon本身不证明强队列稳定。这里只是条件性充分关系，不把所有稳定定义说成等价。

令L(Z)=1/2 Σ_i Z_i²，每个结算批次：

L_after−L_before ≤ Z_i_before*g_i + 1/2*g_i²。

同一决策窗口跨多个deadline时按实际ledger顺序用每批Z^-累加，不能将窗口末Z误作所有批次的乘子。N=1时g∈{−.1,.9}，1/2*g²≤.405。到期批次数可由已发生事件核查，但agent不提前读取未来arrival。DPP参考目标为最小化E[ΣZ^-g−V*r | current causal history]，V=1单位参考，不搜索。

该逻辑源自[Neely原始教材/作者讲义§V](https://ee.usc.edu/stochastic-nets/docs/newtork-optimization-notes.pdf)的标准队列工具；不是本研究新定理。PPO只估计样本cost-to-go，不是逐时刻精确求解条件drift，不继承经典DPP性能界或[CPO](https://arxiv.org/abs/1705.10528)的约束保证。

目标本身可能不可行：三flow同相4ms、1ms期限的burst只有2次资源，90%逐流目标不能同时满足；p=1等场景同理。不可行包保留分母，不能把欠账增长包装成算法稳定。

## 3. 代理与真实deadline的边界

Z数学不变，M继续是ACK代理，不偷换成未报告真实CQF状态。真实指标仅用于训练原reward和事后评估。

一般地，真实miss rate≤epsilon+(Z_end−Z_start)/N+Σ(M_true−M_proxy)/N，故需要代理一致性条件。

冻结模型存在一个可核查的充分条件：单TB单包、无无线与外部CQF混合background、gateway offset0；相邻可能无线CQF入队间隔>2个CQF周期；feedback_ticks<forwarding_ticks+cqf_cycle_ticks。由严格门边界，CQF完成相对入队最长2cycle，下一入队发生前已清空，无buffer竞争。每次成功ACK又早于最早CQF交付，真实按期成功必在deadline前已有ACK。确定性服务推演与真实路径在这些条件下相同。原模型13168>7680ticks且2192<5376ticks满足。

该条件不覆盖隐藏background、非零动态offset、额外转送阻塞、未冻结6G反馈或时延失配；正式83包含不同overlay，逐case审查并实测代理差异，不泛化成任意环境等价。

## 4. 唯一结算与credit时钟

- actor决策t_j：原UL opportunity钟，包括空机会；只读取原31维和已结算四候选历史状态，mask完全复用H规则。
- step推进事件到下一UL暂停/完全drain时t_(j+1)，此前到期的代理批次首次报告；截止结果不会放到t_j observation中。
- 每批只结算一次；记录deadline_tick、reported_at_tick、packet集合、Z^-、g和w^-g。晚交付不抹掉先前违约，双失败/未服务仍计入N。
- c_j=Σ本窗口首次结算w_i^-g_i。G_Z用raw Z^-；G_E用该批前EWMA；G_C用该批前累计率。不能用after统计去惩罚刚产生的miss。
- reset时第一决策前已经结算的cost记initial_cost，独立于action，不强塞给第一个action。episode末complete drain后才reset，不丢未完成包。
- 约束回报G_c(j)=Σ_(k≥j)c_k（discount1）；此前动作通过实际observed cost-to-go接收延迟credit。没有未来outcome在线输入，也不将已知未来标签回填到旧observation。

成本可能为负：高债务flow成功g=−.1释放债务，应获得负cost；不使用无事件的“−lambda Z”逐空步惩罚。

## 5. 最小PPO修改

网络、base critic、优化器、GAE/gamma=.9/lambda=.95、clip=.1、mask和数据不改。仍35维相同初始化；state与有界prior保持上一轮对应Z/E/C映射。没有额外cost critic。

A_r由原base reward GAE得到；A_c=G_c−本episode G_c均值。两者共用原A_r的std，不对cost单独归一化，保留债务压力相对尺度。episode经验均值baseline和Monte Carlo增加有限样本误差，不称无偏最优求解。

特别反例：若某episode仅有尾部一次成本，则所有G_c相同，经验均值会使A_c全部为0；该最小无额外critic原型无法对此分配非零梯度。已纳入单测，不能称cost credit在所有任务下都充分。gamma_c=1而原gamma_r=.9使两个目标时域不同，这是显式、固定的研究选择。原numerical_config保留旧G6 metadata字段只作为相同网络/数值参数来源；新checkpoint format、variant、bindings和本合同是实际训练身份，不沿用旧virtual_queue=false或24episode标签解释本轮。

actor最大化min(ratio*A_r,clipped_ratio*A_r)−(1/V)*max(ratio*A_c,clipped_ratio*A_c)，critic仍只拟合base reward return。cost项单独使用保守上界，不能用reward的min错误地鼓励增加cost。control的cost项关闭时逐参数与旧PPO update一致。

这改变了策略优化目标：总体交付加长期代理违约压力的样本目标。它不是保持最优policy不变的potential shaping。[Ng等原论文](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)的gamma*Phi_next−Phi形式不能被用来宣称真正改变约束目标；本轮也不把未折扣potential差直接包装成约束保证。

## 6. Go、小规模比较、停止条件

先核查数学drift、迟延credit、唯一分母、前后统计、未来信息、mask保护、同吞吐不同约束选择、EWMA/rate排序冲突。反事实必须出现符合成本定义的动作偏好差异才Go。

仅六组：L0/L1/OLD_Z/G_Z/G_E/G_C；old是state+prior，后三者共享同约束优化框架、仅权重载体不同。seed42/7/19；复用旧训练数据前21episode(7模板×3轮)、每episode64ms、完整drain；从相同初始化匹配训练，是小规模control重现，不给旧48episode续训。仅18次，last，不选best，不重启追加预算。

全部跑原83+原21压力，不更改场景或未来failure序列。真实worst-flow miss为主要终点；另报告总体按期、逐流target超额、约束满足flow比例、tail/未交付、Jain及Z终值/峰值。packet始终保留分母。

预登记研究支持判据：G_Z相对L1、OLD_Z、G_E、G_C的压力worst-flow有三个seed同向下降、均值至少1百分点、seed级95%t区间上端<0，总体按期各seed下降不超过1百分点。n=3是探索性，不扩充packet当独立seed；该非劣容忍不是严格非劣统计检验。若不满足，不开启G8，不继续挖同设计，不调V或加episode。理论约束语义清楚不能单独弥补实证缺口。

V3-Z若有效，方法拟创新可写为“融合deadline可达性与虚拟队列长期约束的RL调度”，仍须承认是Lyapunov-inspired、代理约束、有限pilot；若仍负结果，停止当前VQ主方法迭代，把Z留作已完成的辅助/负结果，最终方法贡献应收紧到已有可达性及可复核分析。题目本轮不自动修改。
