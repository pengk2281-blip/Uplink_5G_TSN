# 研究最终收尾：Stage8C-Gated与held-out认证

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。G1～G7=true，G8=false。

本轮最后架构审查与失败后的最终认证均已执行。没有新policy训练，没有改变H/VQ/optimized exact O/R20内核、合同、deadline、CQF、TB失败率或场景。不创建V3，不进入8C-5，不重开Final Method Freeze v2。全部新RL路线搜索结束。

## 最后分支的结论

前提核查：此前student G是软CE prior，并未硬压成唯一scalar argmax；“此前完全没有RL自由度”不符合代码与已有统计。

全部16 development F/B配置（含全部7 strict SLA-FNT）×3磁带，共122880个UL窗口，HFR=SFR=11535/122880=9.3872%，free候选均值2.1041。旧DFR=7.6497%是不同六V2配置/soft near-tie定义，不能与本比例混用。

按结果无关hash选80个自然根，枚举全部free动作×3CRN，执行507次完整suffix；48 census+10 capture共58个完整轨迹。前瞻样本无达到冻结阈值、三CRN方向稳定的五终点差异，无安全一致赢家与预测标签。总体真实RFR未知：不能把0/80确认数写成全域RFR=0；CRN0的3853个free窗口中尚有大量未标注状态。

旧387根仅作回顾性重分类，7个稳定差异根、6个安全赢家，teacher已选择正确动作5个；仅1个未被简单margin/raw VQ/EWMA解决，BC/RL也未解决。预测支持不足（仅8个signed pair），未形成重复可训练的独立RL空间。前瞻与回顾性不混池。

更直接的硬失败：Pareto保留原C1错误动作A，冻结teacher regret=.30438。该动作与正确B/C向量互不支配。因此本轮冻结的“全部保留动作都通过C1安全检查”门槛失败，禁止训练；没有看结果后补scalar/ID guard。这是本轮候选定义的失败，不是所有gated RL的普遍不可能性定理。

37项完整回答、全部配置比例、RFR未知范围与C1向量见[Stage8C-Gated结果](STAGE8_GATED_RESULTS.md)；简单仲裁的回顾性数值与0/0=N/A解释见[旧标签审查](STAGE8_GATED_RETROSPECTIVE_REVIEW.md)。

## 用户授权后的最终认证

Gated证据先封存，再按用户“失败后进入最终held-out认证”的明确授权冻结独立协议，首次语义读取原六条认证trace。执行66个完整回放：六family×五冻结规则，加六family×两个冻结learned方法×三已有seed。没有补seed、重训、选checkpoint或将认证反馈开发。

冻结RL与BC均仅3/18个family×seed通过teacher五指标非劣。H错误为0，student在线exact O调用为0。它们没有成为teacher级可部署替代。

正数同样保留：冻结RL相对BC仅在cert-stress有改善，其余五family的五终点均相同。stress中所有三seed on-time提高1/28，positive average excess降低.025；availability改善幅度依seed变化。六family等权on-time平均提高约.5952pp、avg-excess降低约.004167。这些是描述性单family结果；没有通过跨配置重复与teacher NI，不能回写为RL条件性必要性成立。

Teacher相对H的等权on-time差为+2.4702pp，未调整95%区间[-.5056pp,+5.4461pp]。其同时相对H/EWMA_O/Cumulative_O的九比较调整长期增量门槛未通过。完整正/负/零终点与区间见[最终认证结果](FINAL_CERTIFICATION_RESULTS.md)。

本次为独立登记的终端证据认证，不是原3C成功开发后五训练seed的G8性能认证。没有替换G8定义或让历史失败通过。六个固定短family、每family单TB磁带的有限证据，不证明全网络总体、无限时域SLA稳定或RL绝对不可替代。

held-out在Gated分支期间保持封存；分支封存后已按授权使用并封存认证结果。现在不能再称其“从未使用”。

## 论文定型

1. 建模：面向R20/6G-TSN混合流，建立统一描述无线发送、反馈—重传、CQF转发、deadline与异构SLA的跨域事件模型，说明研究假设和标准参数边界。
2. 结构引导：利用异构VQ表达长期SLA债务，结合H与O构造显式决策先验，审查其对候选动作空间、硬合法性和联合机会耦合的作用及边界。经典VQ公式及框架组合本身不认证首创。
3. 机制与边界：构建并检验VQ结构引导RL框架，通过规则/BC/闭环学习及最后gated候选审查，分析RL增量受有效自由度、可预测性、有限模型与复杂度限制的适用边界。不能表述为已证明RL仲裁独立收益。

现题目可作为机制与适用边界研究保留；摘要与结论应明确“当前冻结模型与预算范围内未建立RL独立/条件性必要性，学习策略没有同时满足teacher非劣和跨配置新增价值”。不写“必须采用RL”“只有RL能解决”或“稳定超过结构规则”。

## 证据、修正与复核

新设计10项测试、82项原结构回归、17项Gated收尾核查、7项认证算术/分母检查通过。新Gated与认证manifest分别封存；先验Final-RL封存字节不改。

本轮仅有一次报告计算修正：预测未认证时不提供真实RFR点估计，且actionable但预测未知的抽样根保留在上界中；原source与receipt保存。候选集、CRN标签、门槛、训练准入没有改动。

此前4N的旧manifest有一处N2_tests.json测试时长/日志字节不一致，原字节无法恢复；这项已披露历史问题继续保留，不能称所有历史manifest全匹配。本轮新封存与Final-RL绑定一致，不抹掉旧问题。

原地重跑review/run/report可能改写封存证据；复现实验使用独立工作区副本。当前封存只读验证命令：`python -m r20_6g_tsn.research.final_certification.verify_manifest`。
