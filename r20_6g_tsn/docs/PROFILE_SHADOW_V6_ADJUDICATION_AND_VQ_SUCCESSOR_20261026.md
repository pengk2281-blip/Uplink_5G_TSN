# 影子H2 V6审定与VQ-Pareto后继

日期：2026-10-26。状态：`V6_FAILED_AS_REGISTERED__VQ_COST_MATCHED_CE_TECH_PASS__FULL_LENGTH_COST_ROUTE_STOPPED`。

## 1. V6原判定保持

V6在1162.715秒内完成24/24条重放，证明1800秒修订预算足以执行精确H2；这关闭了工程可执行性未知，不赋予在线1 ms部署资格。主Beta比较的总及时率增加0.003913，单侧95%下界0.002874，四条Beta tape均为正；但低于预登记0.005幅度门，且E2及时率下降0.011075，超过逐类0.001 no-harm上限。因此V6仍按原协议判定失败，不得改判为Stage 1通过。

分解后，A0/A1/B0/B1分别增加0.1965/0.0200/0.0930/0.0970，E2下降0.011075；数量上周期业务增加623次及时交付、E2减少443次，净增180次。Poisson控制重复出现“周期增加344、E2减少232、净增112”的同向权衡。该证据支持“存在小幅无约束自适应收益和稳定类别交换”，不支持“满足合同的可部署自适应价值”。

## 2. 为什么允许提出新问题

`goals.md`把VQ的职责限定为逐类服务欠账和防止总量优化长期牺牲类别。V6恰好观察到总量规划牺牲E2；若因此永久禁止VQ，前置门会在VQ最有职责的情形中把它排除。但直接在V6 tape上追加VQ或放宽原门同样不合法，会构成结果后改判。

因此后继不是V6 Stage 2，也不声称V6通过；它是由V6生成假设、在全新数据上前瞻验证的独立问题：**因果估计债务能否恢复E2保护，同时保留无VQ H2的一部分总量收益？**

## 3. 后继边界

- 在线事件债务只用来源已知Beta/Poisson期望强度，不读取实现中的真实未上报事件数；所以它是估计服务债务，不冒充真实到达SLA队列。
- 已服务量只来自gNB本地成功解码与静态CQF规则重构的虚拟影子，不读取真实网关占用或最终交付。
- 使用全新开发44000—44001、Beta 45000—45003及Poisson 46000—46001；V6的41000、42000—42003、43000—43001禁止用于选择和门控。
- 匹配比较固定强基线、同一精确H2无VQ和加估计债务的H2；VQ只改变逐类及时交付的MaxWeight权重。
- VQ后继必须相对固定基线满足五类no-harm，相对无VQ H2使E2至少改善0.005且置信下界大于0，总交付相对固定基线置信下界大于0，并保留无VQ正总增益的至少50%。
- 即使通过，也只证明VQ在该冲突中的条件增量；学习价值和RL增量仍需后续独立验证。

## 4. 本轮执行结果

已冻结技术合同并实现因果估计债务、逐类权重和加权两期影子H2原语。技术预检只核对新旧tape隔离、信息权限、合同保护阈值和训练关闭；不运行业务流量，不读取任何新端点。业务矩阵仍未授权。

随后执行了全长度、目标盲成本门。初版因未继承V4场景签名缓存而在240秒门内未完成；补回该缓存后的第二次有界复核仍在相同硬门内触发`TimeoutError`，均未提交结果、未读取业务终点。按照两次实质不同失败触发复核的规则，停止“逐类精确加权完整两期`9×9` H2”当前实现路线，不再局部微优化或重复成本门。

该停止只评价工程路径，不评价VQ收益。VQ-Pareto问题仍有依据，但下一比较器必须前瞻改为成本匹配的强非学习方法，例如共享同一因果影子、估计器和动作集的单期Lagrangian/MaxWeight或明确标注的近似H2；它不能冒充当前精确加权H2。完成新的公平性、复杂度和门控设计前，不签发业务授权。

配置：[jf_r20_shadow_vq_pareto_successor_v1.json](../configs/jf_r20_shadow_vq_pareto_successor_v1.json)。实现：[jf_r20_shadow_vq_pareto_comparator_v1.py](../research/jf_r20_shadow_vq_pareto_comparator_v1.py)。技术凭证：[results.json](../artifacts/jf_r20_shadow_vq_pareto_preflight_v1/results.json)。成本停止：[failure.json](../artifacts/jf_r20_shadow_vq_pareto_cost_preflight_v1/failure.json)。

## 5. 成本匹配强非学习比较器的前瞻结果

按上一节边界，新后继不再冒充精确H2，而是对固定9动作做一期穷举虚拟CQF投影。无VQ臂最大化预计总按期交付数；VQ臂在完全相同的公开候选、因果影子、动作集、分层公共随机数和CQF投影上最大化`sum_c (V+Z_c)D_c`。两臂唯一方法差异是估计服务债务权重；并列动作统一按登记动作编号选择。固定动作仍保留为传统基线，但不与上述两臂混称“成本匹配消融”。

定向测试3项通过。正式短程接口使用同一技术namespace和tape只改变抽样数；16对32样本时，无VQ和VQ两臂的31次动作一致率均为`0.903226`，超过预登记`0.8`门。32对64的补充检查均为`0.935484`。全部决策真实走过正式回调，实际CQF状态读取为0、业务端点访问为0、训练更新为0，并形成非零估计债务。早期一次检查曾把样本数写进namespace，因而同时改变到达、信道和抽样旋转；其低一致率文件只保留为无效诊断，不作为样本不稳定证据。

完整长度成本门未通过。32样本的Beta/Poisson×无VQ/VQ四单元串行复核在300秒聚合硬限内超时；纠正无效诊断的连锁影响后，原登记16样本已用同场景16/32检查证明稳定，但相同四单元复核仍在300秒内超时。两次均由正式1000＋5周期路径执行，业务端点和训练访问均为0。由于两次有实质差异的有界成本尝试均失败，停止当前“一期随机虚拟CQF穷举”实现的局部微优化和相同重跑。

因此，本轮已经建立了**公平、因果、目标一致的比较器定义与可调用实现**，但尚未建立**满足当前聚合预算的正式业务比较器**。它不能进入全新业务矩阵，更不能据此开放RL。后续只有两个合法选择：另立明显更便宜的非学习近似并先做相对当前CE的目标盲保真门，或在明确说明总矩阵代价后前瞻修改聚合预算；不能直接删掉强比较器、降低科学门或读取旧业务tape绕过成本问题。

后继配置：[jf_r20_shadow_vq_cost_matched_ce_v1.json](../configs/jf_r20_shadow_vq_cost_matched_ce_v1.json)。实现：[jf_r20_shadow_vq_cost_matched_ce_v1.py](../research/jf_r20_shadow_vq_cost_matched_ce_v1.py)。接口与稳定性凭证：[results.json](../artifacts/jf_r20_shadow_vq_cost_matched_ce_preflight_v1/results.json)。16样本成本停止：[results.json](../artifacts/jf_r20_shadow_vq_cost_matched_ce_cost_preflight_v1/results.json)。32样本成本停止：[sample32_aggregate_timeout.json](../artifacts/jf_r20_shadow_vq_cost_matched_ce_cost_preflight_v1/sample32_aggregate_timeout.json)。

## 6. 四节点场景缩减后继

为执行上一节允许的“明显更便宜近似＋保真门”，另立四节点场景缩减CE；它没有删除动作、影子CQF或类别债务，只把每动作公共分层场景从16个缩减到4个。全新业务tape仅预留未访问，技术轨迹与父比较器隔离。

目标盲保真门通过：在同一技术namespace、同一tape和31次正式决策上，4节点相对16节点的动作一致率在无VQ与VQ两臂均为`0.935484`；非零估计债务成立，真实CQF读取、业务端点和训练更新均为0。这只说明四节点近似在登记技术轨迹上保留动作，不是业务效果等价证明。

随后唯一一次1000＋5周期、Beta/Poisson×无VQ/VQ四单元成本门仍在300秒聚合硬限内触发`TimeoutError`。因此把场景数从16降到4不足以使当前正式路径过门；该结果没有分离各单元耗时，不能进一步声称某一内部模块是主瓶颈。按预先停止条件，不继续降到1/2节点，不重跑相同成本门，不追加并发或预算。

当前审定为：强比较器的因果定义、匹配消融和技术轨迹保真均已建立，但在现有300秒聚合合同下仍无正式业务可执行实现。VQ-Pareto业务价值、学习价值和RL增量全部保持未知。后续若无新的架构级复用证据或明确的预算重定义，不再为这个比较器增加实现投入。

缩减合同：[jf_r20_shadow_vq_cost_matched_ce_reduced_v1.json](../configs/jf_r20_shadow_vq_cost_matched_ce_reduced_v1.json)。保真凭证：[results.json](../artifacts/jf_r20_shadow_vq_cost_matched_ce_reduced_preflight_v1/results.json)。成本停止：[results.json](../artifacts/jf_r20_shadow_vq_cost_matched_ce_reduced_cost_preflight_v1/results.json)。
