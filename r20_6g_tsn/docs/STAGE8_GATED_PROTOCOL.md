# Stage 8C-Gated 最后分支：结果前登记

本分支是 Final-RL No-Go 后提出的新假设，不能回写为原方案。旧 N1/N2/N3 与 4N No-Go、G8=false 全部保留。

## 三层与证明范围

1. A_H 完整继承 physical candidates、H_now/H_skip、last opportunity/retry tier、deadline/feedback/preparation/CQF/resource 合法性。逐状态与 frozen exact O 的 mask/H 一致。不修改内核或合同。
2. 保留既有 4N conservative interval strict-winner certificate；其他状态用逐 flow 独立坐标 `(X_i, Z_i ΔX_i, -U_i/T_i, -Y_i ΔU_i/T_i²)` 的 Pareto 非支配集。U 仅 Class A 且 O.time_masks 安全时使用；没有跨坐标数值比较、加权和阈值 epsilon。所有量用 Fraction 精确比较。Z/Y 非负，债务坐标与原机会坐标存在冗余，必须披露，不能声称其增加了新的 Pareto 判别力。VQ 的独立显式引导仍由原结构 teacher 的 CE 梯度承担，不能把冗余输入称为引导贡献。
3. 单候选直接执行，多候选才能仲裁；网络 mask 限于该集合。scalar G 只作 teacher prior，不能删候选。没有 gap 备用搜索。

这里的 dominance 是**冻结四机会、已知 cohort、固定 H-EDF 续策略的期望机会向量支配**，不是全时域路径/SLA支配定理。其对非负债务保证当前 G 不劣，但不保证未来 arrivals 下最优。原 C1 必须另做全候选验证：若集合包含具有正 exact-teacher regret 的 C1 错误动作，本设计不满足用户的 100% C1 要求，禁止训练和部署。不得结果后按 ID 或 scalar-gap 补 guard。本轮仍完成无训练诊断，以区分结构自由与长期相关自由；实际轨迹继续用 frozen B4。

## 调查框与预算

使用 4J 原 51 点中的全部 12F+4B，包含全部 7 strict SLA-FNT；35I 只引用原区域计数，不作为正证据。协议、deadline、10% TB失败、CQF、合同、1280ms时域和 FLUSH 不变。每配置 CRN0/1/2 全决策 census，共48完整轨迹。与归档 B4 action/event hash 和业务终点逐项核对。

每配置在 CRN0 自然轨迹的所有 Pareto multi 窗口中，按 SHA256(id|tick|Gated-prospective-v1) 排序选最低8个（不足则全部）。选根不看标签/最终性能。第二次同磁带重现捕获，最多16完整 capture轨迹。所有保留动作×3 CRN完整 suffix，最多128根，不只 top2。原动作若被新集删除，额外回放它作为 endpoint restoration control，不能当作 RL 合法动作。4K已有387全动作根作独立标注的回顾性重分类，不能与前瞻样本混池或冒充新验证。

未来 arrivals、每packet/attempt TB随机量、链路延时和反馈机制固定；根前已开始尝试保留，包括未解码。**反馈内容/发生时刻会随当前动作内生变化，不能强制相同反馈，否则不是仅改动作。** 所有后续控制均 frozen B4；CRN0原动作业务终点精确恢复。有限 suffix 的较优动作不称全局最优，也不能据此证明多个连续 free 动作部署效果。

## 比例与因果判据

HFR=multi_H/all_UL，SFR=multi_Pareto/all_UL；同时报告 nonempty 分母。Legacy DFR=1175/15360=7.6497%，属于此前六V2配置的 soft near-tie census，不能与本16配置、三磁带、不同集合比值混用。

长期 difference：同一 pair 至少一个五终点差异在三CRN均达到配置JSON中冻结绝对阈值并同向。Actionable：某个候选对其他每个候选三CRN均约束不劣，至少一项同一核心SLA改善≥.001；on-time损失≤1pp，availability不恶化。完全相同终点候选可以共享最优集合，但集合等于全部候选时没有可学习标签。冲突而无一致赢家单列，不用新reward/scalar临时制造“最优”。报告 flow-level 分配、Z/Y冲突、同吞吐差异，以及 O horizon 外的 packet-outcome传播；终点差异不自动称 long-horizon coordination。

RFR还要求合法当前观测跨配置可预测。未标注总体窗口只能报确认下界、分层抽样估计及最坏上界；样本零不能写总体RFR=0。采用 n/min(8,n) 的分配置等概率抽样权重；重叠归档标签不能补入前瞻估计。

## 简单仲裁与预测

F0 uniform expected root success；F1 released miss-margin；F2 raw Z+Y/T；F3 released EWMA-epsilon，各在同一 free 集内 EDF/ID tie。F4/F5 第一阶段仅评估冻结4N checkpoint6（42/7/19）重新mask的 BC/RL，用于参考；它们没有本分支训练，不用于宣称正式 Gated RL 相对公平BC的胜负。

可预测性只比较固定 menu margin/Z/G/G6/retry/slack/EWMA 的 LOCO signed pair comparator。在训练配置内挑 comparator，测试配置全根/动作/CRN不参与选择；无配置ID、packetID、未来最终N特征。至少20 stable pairs、3配置、每符号5，accuracy≥70%、balanced≥65%、高于fold训练多数baseline≥10pp同时成立。含等值预测用训练多数符号。只有当前observation可证预测的 actionable 根计入 confirmed RFR；总体值仍有未标注/跨分布不确定性。

训练准入须 C1/H 安全、SFR≥1%、free≥1000、至少20 actionable根跨3配置且含F、重复类型至少8根跨2配置且含F、预测门槛全部通过；还必须存在简单F1/F2/F3未能同等解决的空间。预算、seed、split、原4N网络/critic/reward/CE/PPO参数由JSON冻结。准入失败不训练BC/RL，不补seed、不改loss/free-set。若准入通过才实现一个受该mask约束的极简arbiter及等预算BC；验证必须全seed在至少2validation配置同一核心SLA≥.001优于简单规则和BC，同时teacher NI全部满足，无新SLA/结构伤害。

失败时封存本分支，返回 Final-RL No-Go，永久停止新RL路线。随后另立最终认证协议：认证冻结structured方法与组件消融的有限系统表现/适用边界，不能把认证改作RL搜索或改判G8。认证数据在本分支证据封存之前不可语义读取；方法、比较、统计规则必须在认证读取前另行冻结。
