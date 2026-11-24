# 阶段8：重传余量保护预定义合同

本轮仍为隔离、确定性机制核查，不训练、不改PPO/旧C/历史凭证/正式83场景/G8规则。旧24诊断case保持逐字节来源，新增三个有限反例与六组历史反事实，单独保存。先固定本合同和config，再执行。

## 可达性集合

当前已准备候选p，剩余尝试预算b=max_attempts−attempt_count。S(t)为从max(t,ready)起公开合法UL机会，容量足够且名义成功完整交付E(end)≤d。E使用冻结decode、forwarding和strict CQF。C2(t)包含(a,b)且两机会均属于S、`start_b >= end_a + decode + feedback + preparation`；它只表达一次失败后的合法补救路径，不知道失败将发生。

H(t)=2，当剩余尝试预算至少2且C2非空；S非空时H=1；否则0。H_skip由删去当前机会的同一计算得到。原始UL数量不能替代H，因为反馈/准备/剩余attempt限制会使多个机会不能构成重传链。已处于第二次尝试的packet不能再次获得一个未允许的retry。

状态至少分为retry_reserve_available、multiple_success_slots_without_retry_reserve、isolated_success_only、physically_unreachable；同时明确remaining_attempt_budget及是否已是final_allowed_attempt。第一种包括两种发送结果的时间可能性，不是两次都成功、不是未来资源保证。

本轮结构预算为“允许一次失败后仍能补救”，来自用户诊断目标；不修改冻结业务的可靠性目标。p=.1、iid、两机会都有资源时1−p²=.99仅为单包名义潜力；p=.7同预算仅.51，持续双失败实际仍0。另报告若要求rho，最少m使1−p^m≥rho；超过剩余预算直接不可满足，不截断冒称达标。已有Z的epsilon=.1不能未经说明被当成每包.99目标。

## 固定规则

字典序tier：

0. H_skip=0：最后名义成功机会，保留原guard最高保护。
1. H_now=2且H_skip<2：当前是最后可保留一次失败补救链的起点。
2. 其余名义可达候选。

P1R在tier后用deadline/ID；P3R在tier后用−Z/deadline/ID。HR_EWMA、HR_cumulative只替换历史score，其余相同。保留旧P0/P1/P2/P3/EDF控制与公开标签。没有lambda扫描或事后调优。

同tier竞争仍不能保护所有packet，也没有给定无代价的未来重传资源；必须报告总按期损失和公平损失。tier1不能抢tier0当前最后成功机会；本轮不取消该冲突约定。

## 预定义反例和历史目标

三个额外case：一个已有失败的长deadline packet与新packet竞争，核对P1R/EDF是否真的可产生不同动作；最后成功机会与retry reserve冲突；两个同deadline都想保留retry但只能占一个机会。输入/失败分支先落suite，然后运行，不按性能选择。

六组历史case包含此前四组，以及相同累计N/M、不同顺序，和不同流到达计数。当前两packet/.75ms机会完全相同；流真实累计最差失期与max Z分别评估，不能通过选择max Z目标来循环证明Z必要。M/N相同但Z不同可能只表示不同目标；累计比率和累计数量不同也可能导致债务不优。

## 验收解释

本轮有效证据入口只认证计算、因果性、资源、共享输入、分母、复现和保护文件，不开G8。正式训练建议要求修复反例、跨场景有支持、与EDF有价值差异、Z对普通历史统计有独立增量；不降低门槛。若P1R与EDF在主suite仍等价，或P3R被EWMA/累计统计匹配，必须写明。
