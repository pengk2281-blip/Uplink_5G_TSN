# 原VQ引导PPO真实更新归因：恢复范围与结论

2026-10-07。执行用户“排查原训练的真实更新归因”。研究对象保持既有6G-TSN模型、原Z/Y-H-O teacher和B4 PPO；BC/B6继续作为必要对照。不是新RL路线、改loss或恢复训练。

## 恢复了什么

B4/B5/B6×seed42/7/19，在原checkpoint0/3之后的第一minibatch，共18个原更新边界（更新1/121）。按原轮转顺序，两处自身配置都为dev-normal。

12条冻结policy自身轨迹、30720个决策重建完成；对应原action hash、合同metrics、Z/Y债务、exploration成本、结构计数和完整FLUSH均一致。BC直接使用原静态teacher数据。原采样RNG在checkpoint3/6字节核对通过，首批own/static索引一致。

在保存的确切更新前参数上恢复了PPO（含entropy）、自身teacher CE、静态teacher CE以及原加权完整梯度；从保存的Adam状态推导首批算子方向。独立实现重算了目标、GAE、梯度、Adam公式、teacher标签/数值输入及全7680静态动作计数。

**没有调用Learner.update或optimizer.step，没有生成新checkpoint。** 用临时functional forward检查原步长的预测有限变化，不持久更新参数。这次有12次原轨迹重建及前向/求导，不能称为“环境步和前向均为0”。

历史逐batch更新后参数没有保存，所以有限delta称“基于同源重建目标与保存moment的推导”，不是历史逐batch后的实测记录。相同源、配置、磁带、checkpoint及输出凭证为输入重建提供依据，但新输入不是原历史保存文件。

## 当前得到的四项结论

### 1. 在恢复边界上，B4指导没有被PPO普遍抵消

六个B4单元的加权指导局部方向均有利、原首批指导目标与完整目标有限变化均下降。初始化seed42/19的PPO子目标一阶变化为正，但指导下降更大，完整目标仍下降。因此不能把这些节点解释为“PPO淹没或普遍抵消teacher”。

该结论只覆盖更新1/121，不证明中间训练全部如此，不证明RL有独立收益。

### 2. 指导目标下降仍可同时出现结构动作恶化

初始化九个单元的首批指导目标均下降，但临时原步长策略在全7680条静态teacher记录中均有402～407条结构regret增加。B4、BC、B6都出现，故不是RL独有现象。

初始化所有合法logit精确相同，原greedy由deadline/ID打破平局。首批学习打破这些平局后，目标优化与冻结G优先级保持没有等价关系。全部恶化来自joint和stress：joint为82～84条，stress为320～323条，normal为0；并非新增或改变了场景。

在已封存logits上的posthoc只读核对进一步发现：九个单元的**全teacher平均CE也下降**。因此不能只以“首批CE好但总体CE差”解释这些行为差异。平均拟合、部署argmax及精确G-regret须分别检查；不能据此直接更改loss、权重或标签。

这些是原步长静态探针结果，不是新闭环SLA变化。7680记录可能重复，计数不是7680次独立统计试验。

### 3. 目标下降不等于实际跨过动作边界

checkpoint3后九个单元中七个的全静态teacher greedy动作完全不变；B4 seed19和B6 seed19各改善1条、恶化0条。六个B4目标均下降，却只有一个B4节点发生一条greedy改善。

这把“指导进入梯度”“目标下降”“关键动作改变”分开，不能用loss数字直接认证调度收益。

### 4. 保存的一阶moment可使特定当前目标反向

B6 seed7/19在原更新121的推导Adam方向上，当前完整监督目标一阶及有限变化为正。这两个单元没有PPO回报项，不能解释为RL破坏指导。

对同一实际二阶分母d作精确代数分解：Δ=−kβ1m_before/d−k(1−β1)g_clipped/d。当前梯度分量对当前完整目标一阶变化为非正，但保存moment分量的正贡献更大，造成总方向反向。全部18单元的分解与原推导delta一致。

这是**固定分母下的代数归因**；不是分别重跑两个Adam，也不是对PPO/CE做独立优化器因果对照。保存moment来自整个此前历史，未分解其历史配置来源；不能断言“stress造成动量错误”或“动量导致最终SLA失败”。

## 排查结果如何完善原创新点

- **跨域建模：**原反馈、deadline、CQF、报告释放及异构合同已与实际RL输入/成本绑定，增强了模型到训练的可复核链。模型原创性并未因此自动通过。
- **VQ结构引导：**证据更清楚地证明指导确实进入原完整目标；同时揭示指导拟合下降与H集合内的G优先级保持不等价。H合法性与软VQ/O排序贡献继续分开。
- **RL调度：**当前问题已从猜测“PPO抵消teacher”缩小为原指导目标、argmax排序及带历史状态的更新之间的传递。BC/B6同类现象说明不能把它归为RL独有失败，更不能据此证明RL必要性。

这三条是原方法证据完善，不是三项新创新。下一项完善仍须锚定原引导PPO的具体缺陷；旧E2表明仅改对称标签不能修复其类外排序，旧E5投影仍No-Go。当前没有因果验证的修复，不直接更换算法或恢复训练。

## 仍未恢复的部分与正式状态

只恢复这九组原训练中的18/2160个边界首批；其余2142更新的中间参数、完整自身目标、joint/stress实际更新及全程失败因果链仍未知。恢复全部过程需要原预算下的受控训练重放与完整记录，仍受训练停止锁保护；本轮未执行。

Learning/Amortization/Closed-loop Benefit及RL独立必要性false保持；原E5-A1与全部No-Go不改。G8_original=false，G8_claims_closure=true。无V3、正式8C-5或认证开发读取，历史4N绑定例外继续保留。

## 凭证

- [执行前协议](MAINLINE_BOUNDARY_ATTRIBUTION_PROTOCOL.md)
- [18个边界结果](../artifacts/mainline_boundary_attribution_v1/RESULTS.md)
- [独立复核](../artifacts/mainline_boundary_attribution_v1/review.json)
- [覆盖与零更新计数](../artifacts/mainline_boundary_attribution_v1/completion.json)
- [posthoc代数归因与全teacher CE](../artifacts/mainline_boundary_findings_v1/findings.json)
- [综合结论](../artifacts/mainline_boundary_findings_v1/RESULTS.md)

只读验证入口分别为`research.mainline_boundary_attribution.review --verify`与`research.mainline_boundary_findings.run --verify`，模块前缀为`r20_6g_tsn`。它们只核对封存；不重新执行轨迹或研究计算。
