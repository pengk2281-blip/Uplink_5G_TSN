# Stage 8B：idle、双head与constraint critic诊断

2026-10-04。G1～G7=true；G8=false；原Stage 8B development仍为**No-Go**。本轮只执行冻结checkpoint诊断，未训练B1、未启动held-out、未改变算法/配置/预算/旧凭证。受保护历史文件9557份。

## 1. 742个idle窗口的直接来源

所有742个窗口均来自seed7：331个只有一个合法packet，411个有多个合法packet。每个packet已经准备完成、资源容量合法、当前名义成功路径满足deadline。全部处于H的tier2，且H_now=H_skip；最后成功/重传机会被idle丢失的窗口为0。

逐条保存`idle_events.json`中的packet/idle logits、即时u、债务v、k、rawZ、rho、H、mask、softmax及实际argmax。它们都是**确定性评价argmax**，不是随机采样。独立softmax逐条误差≤2e-6；masked概率为0；mask错误、负债务项、随机采样idle均为0。

`logit_p=u_p+k_p*rho_p*log(1+Z_flow)`，`logit_idle=u_0`。债务项非负；固定u增加正债务项只能降低idle概率。全部742窗口中u_0本来就超过合法packet的u，最终仍超过u+v。443个窗口至少有一个候选获得正债务项；648个窗口即使在当前Z/rho/fast-u不变时令合法k达到设计允许上限1，也不能压过idle。此上限检查是代数诊断，没有训练或系数搜索。

idle相对最佳合法packet的最终logit差：最小0.000931382，均值0.355489668，最大1.403392792。不存在共同logit平移改变softmax的错误。两个head生成同一个softmax中的实数logit；当前自由u与有限范围k的控制能力不平衡是结构局限线索，尚不是已证明的计算/尺度bug。

## 2. 发送/等待的业务条件与必要性范围

冻结无线-only配置的最小UL开始间隔为13168 ticks；名义成功后的最坏CQF完成跨度上界12504 ticks；失败后的重传准备跨度12604 ticks。无线与CQF在相邻机会间隔内隔离，重传已能在下一机会前准备好。本组无能耗惩罚、包长相同、名义p时间齐次。这排除了本组中“为避开当前下游拥塞而等待”的直接解释。

公开时序审计中，742次idle均保留原H的最大可尝试能力，但浪费当前机会、推迟最早交付。**H不变不表示联合SLA最优动作已被证明**。未来packet竞争、已学习的后续动作以及反馈/债务路径仍可能不同。没有当前信息可认证的必要idle证书（0份）不等于全局必要idle次数为0。

额外对当前已知packet与公开名义UL slots做一次成功路径最大匹配上界检查：212次idle会降低当前已知packet的名义可交付数上界，530次不降低。前者在固定续策略干预中仍有56次idle优于最高分发送、94次发送更好、62次总按期相等；后者为3、43、484次。因此上界下降可以定位跨packet容量风险，却不能直接用作“相同SLA/续策略必然不劣”的资格证书。没有将此诊断变成新guard或新算法。见`joint_idle_capacity_review.json`与`joint_idle_effect_crosstab.json`。

存在无候选/尚未准备/超容量/无按期路径时，idle需要保留；H-critical时原mask已禁止idle。要增加“有可达候选就必须发”的发送资格规则，需要证明该规则在当前合法信息下不会破坏有意义的等待。本轮没有获得足够的联合支配证书，不能把合法动作空间的改变直接登记成mask bug修复。

## 3. 成对单动作因果干预

在同一个实际瞬时状态比较NEW与Z0，发现4410个动作差异：seed42为2080，seed7为2330。没有按分叉轨迹的相同序号对齐。每个窗口只替换一次动作，然后使用**同一个冻结NEW policy**继续到全部报文排空；future TB结果只由原事件内核消费，actor/mask从不读取。24个case的原动作分支均逐packet复现原N/O/逐流终点，checkpoint hash不变。

所有742次主动idle均另外测试“发送当前最高combined logit的合法packet”：

| 对同一冻结续策略的最终总按期数 | 次数 |
|---|---:|
| 改为发送更好 | 137 |
| 总按期数相等 | 546 |
| 保持原idle更好 | 59 |
| 逐流N/O全部相等（相等总数中的子集） | 514 |

对原idle优于最高分发送的窗口，进一步枚举全部合法发送动作：59个窗口完成检查，其中36个窗口的idle按期总数严格优于全部即时发送选择，29个窗口对总按期/正超额/worst-flow均不劣于全部发送选择。**这是实际固定trace及同一后续策略的反例，不是全局最优或期望最优idle的证明。**真正全局必要idle次数仍为unknown。评价者事后所见反例不得用于决策时的资格规则。

因果效应互斥汇总（优先顺序：idle退化→SLA改善→总按期改善→逐流无影响→额外miss→重新分配/混合效果）：

| seed | 类别 | 次数 |
|---|---|---:|
| 42 | no_per_flow_effect | 1925 |
| 42 | redistribution_or_mixed_effect | 94 |
| 42 | improves_overall_delivery | 25 |
| 42 | extra_miss | 35 |
| 42 | improves_SLA | 1 |
| 7 | idle_degradation | 165 |
| 7 | redistribution_or_mixed_effect | 82 |
| 7 | no_per_flow_effect | 1752 |
| 7 | extra_miss | 94 |
| 7 | improves_overall_delivery | 155 |
| 7 | improves_SLA | 82 |

完整多指标重叠标记保留在每个intervention记录，Z/rho/H/epsilon/恢复期分组见`causal_analysis.json`。不同窗口的单动作效应不能相加为政策级收益。NEW与旧Z0架构也不同，差异不能全部归因于Z。高债务改变logit已有证明，独立性能效应仍未认证。

## 4. 初始化复核

分别固定每个最终policy所见的当前状态，以原seed和未改runtime重建初始化（未保存的初始checkpoint、原始梯度轨迹均不冒称已取得）：seed42初始idle偏好56次，最后为0；seed7初始2371次，最后为742次。其中605次最后idle在重建初始化时也偏好idle，137次是后来新出现的偏好。最终这些窗口的平均logit差由0.782005315下降至0.355489668。

另做严格同状态的跨seed初始参数干预：对seed7最后trajectory的5274个有候选窗口，初始seed7选择idle 2371次、初始seed42为6次；对seed42最后trajectory的4795个有候选窗口，对应初始seed7为2735次、初始seed42为56次。这隔离了初始化对同一瞬时logit偏好的影响，仍不等于重建原学习过程。最后trajectory中的2371等数字也不能当成初始policy自己运行时的idle计数。

这支持“种子/初始化偏好与有限训练后的残留发送/等待偏差”作为风险解释，不证明原训练全部因果过程。不能据此重选seed、改变初始化偏置、增加episode或称债务head制造了全部742个idle。

## 5. 双head梯度审计

使用最后checkpoint在24条冻结贪心评价轨迹上重算loss/梯度；不执行optimizer.step。它不是原训练每次minibatch的历史梯度恢复。fast/slow参数组完全不交叉：fast进入slow/cost critic梯度为0，slow进入encoder/u/idle/reward critic梯度为0。没有发现共享encoder的反向梯度污染。

| seed | fast梯度范数均值 | slow范数均值 | encoder | slow debt head | cost critic | action-logit目标cosine均值 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 15.3694 | 21.7978 | 0.0571313 | 0.16254 | 21.797 | -0.183141 |
| 7 | 14.0294 | 12.07 | 0.245377 | 0.191112 | 12.0677 | 0.0344443 |

参数梯度cosine为0，来自分支不相交；action-logit目标cosine另算。seed42约-0.183、seed7约+0.034，不能用它证明seed7梯度冲突更严重。分离梯度并不隔离前向表示变化、采样数据变化和两个分支共同作用的最终概率。4:1继续冻结，不把它表述为双时间尺度收敛定理。

## 6. Cost critic可靠性

该critic学习未折扣逐流MC g-return，不是TD目标。完整每flow目标均值/方差、预测均值、MSE、EV、诊断一阶TD残差、advantage符号/尺度/极端比例保存在`critic_gradient_cases.json`。一阶残差只用于诊断，未替换学习规则。

| seed | EV f0均值 | EV f1 | EV f2 | EV f3 | cost MSE均值 | constraint advantage SD均值 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | -0.014379 | -0.003269 | -0.000731 | -0.007822 | 27.206178 | 2.495749 |
| 7 | -0.001388 | -0.059260 | 0.000897 | 0.000280 | 9.659506 | 2.446847 |

两seed解释度都很低，**没有cost critic收敛认证**。seed42的原始MSE反而较高，目标分布与seed7不同；不能从两个seed直接推出“critic失真是seed7 idle的独立原因”。最后checkpoint评价也不能代替训练时估计诊断。当前评价动作不使用cost critic输出；它只在过去训练优势计算中发挥作用。原路径中critic不直接更新fast idle参数；仍可能通过行为数据/概率间接影响后续训练，这条因果关系未被单独识别。

## 7. 最小修复准入审查

| 允许修复类型 | 审计结果 | 本轮准入 |
|---|---|---|
| A idle接口缺陷 | 退化已定位；idle是原合同有意允许的动作。缺少因果合法且保留等待收益的资格证书；事后有反例 | 否 |
| B mask/normalization错误 | 逐条mask与独立归一化均正确 | 否 |
| C 双head尺度计算错误 | 未发现单位/符号/归一化错误；fast偏好压过慢项属于已注册结构控制能力及学习结果 | 否 |
| D 共享encoder梯度污染 | 跨分支梯度为0 | 否 |
| E critic错误导致actor退化 | critic可靠性不足；唯一原因与可定位实现错误均未证实 | 否 |

**不产生B1-fixed。**直接禁idle、改初始化/乘子尺度、换critic或增加学习预算会成为新的算法/训练选择，目前没有足够依据登记为本轮允许的bug/最小结构修复。实际单动作审计已经覆盖原742个窗口，但没有B1零训练准入验收或B1开发重跑。

原开发规则完全保留：seed7原NEW相对Z0按期率损失5.316840pp、worst-flow增加4.101563pp，仍违反≤1pp损失和两seed不劣要求；seed42的条件性改善不能抵消另一seed失败。development仍No-Go，held-out未启动。Stage 8B有限探索结束，不进入Candidate C、新critic、attention、MARL、大网络或更多训练。它们只能列future work。

## 8. 回归与学术结论

新增16项诊断正确性测试；普通discovery与原正式runner各584项通过。测试包括模型不更新、原分支隔离、同动作完整事件重放、贪心实现等价、未来TB不进入当前输入、梯度分离、日志序列化等价。测试用临时对象验证原有小更新逻辑不计入研究训练；研究checkpoint/seed/episode预算均未增加。

为可复核地处理全部4410次单动作干预，评价进程仅延迟Context日志字段序列化、独立并行执行case；原内核、事件、actor输入和时间均未改变。普通/延迟日志在完整事件测试中等价，原动作分支与旧N/O逐包一致。只优化诊断计算，没有替换模拟器。CPU耗时不进入事件ticks。

可以保留原题目及三层贡献框架，但证据强度继续分开：H是当前实证最强方法部分；VQ具有长期约束递推和单调策略引导机制；VQ独立性能优势未通过认证。第三项分析可以加入“单调债务通道、梯度隔离与动作改变不足以保证收益；发送/等待竞争、可偿还性与长期critic估计共同限定适用范围”。不能宣称队列稳定、SLA端到端保证或VQ稳定显著领先。

正式后继凭证：`artifacts/stage8b_idle_audit/review.json`；原`STAGE8B_EXECUTION_INDEX.md`、原development及G1～G7凭证保留其历史内容。
