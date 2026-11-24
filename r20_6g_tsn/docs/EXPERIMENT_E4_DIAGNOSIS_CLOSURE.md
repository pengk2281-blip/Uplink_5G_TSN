# E4结论与本轮学习机制诊断收束

2026-10-07。课题仍处实验阶段。E4已执行、复核与封存，5项设计检查及9项结果检查通过；219项工作区绑定和3项本机Adam运行实现绑定匹配。9模型×74既定根状态，共666个单元。研究policy更新、环境步和认证数值读取均为0；3次synthetic tensor optimizer step仅用于检验公式。

## 有证据支持的结论

1. 原teacher sampler可恢复：B4/B5/B6各三个seed的采样重放在checkpoint3和6均与原generator bytes及optimizer计数一致。最后episode固定为stress，不是新选择的场景。末批监督方向的正负分类与E3总体静态CE完全一致。
2. CE与Adam方向不能互换。B4 seed42全部72个错误的静态CE方向不利，但保存末次Adam算子在最终参数处的投影全部有利；B6 seed7静态CE方向全部有利，末次Adam算子投影全部不利。
3. 无RL回报的BC，seed7/19末次Adam投影均对72个错误有利；seed42为71个有利、1个不利。不能把有利优化器投影称为RL特有作用。
4. 假设只用原比例静态teacher全批梯度计算下一步Adam时，结果依然受保存moment影响：B4 seed42/7均72有利、seed19均72不利；BC seed42均72不利，seed7/19均72有利；B6分别72/0、69/3、71/1有利/不利。这是明确移除未知目标项的代数假设，没有实际下一步训练。该假设的9个全批梯度均未触及原0.5裁剪阈值，不能用此解释历史完整目标裁剪情况。

上面所有“有利”只指对应向量在最终参数处增加teacher相对实际错误动作logit margin的一阶投影。E2所记录的全部模型仍有相同72个错误，这个事实不变。没有将末次算子投影转换为历史有限步改善或部署收益。

## 原目标的恢复边界

|方法|原目标|当前可恢复部分|缺失部分|
|---|---|---|---|
|B4 Full guided RL|PPO含entropy + λ/2×(自身teacher CE + 静态teacher CE)|最终参数、Adam状态、静态teacher数据、采样索引；静态项可在最终参数处求梯度|自身逐步状态/labels/oldlogp/advantages、原中间参数、历史完整梯度|
|B5 BC|两个静态teacher minibatch CE的均值|末批完整监督目标与索引，可在最终参数处求梯度；Adam状态|实际更新前的参数、前一moment、历史逐批完整梯度|
|B6 无RL回报蒸馏|(自身teacher CE + 静态teacher CE)/2|静态部分、采样索引、最终参数及Adam状态|自身逐步状态/labels、原中间参数、历史完整梯度|

value网络与policy参数独立。B4原最后λ约0.2，静态项实际系数约0.1；B6静态项系数0.5；BC静态目标系数合计1.0。不同原目标和参数位置之间的方向差异不是RL作用的因果对照。

仅从现有汇总文件，完整PPO与自身teacher梯度仍无法直接重建；不通过新训练或历史policy更新重放来填补缺口。保存post-step moments足以计算Adam代数向量，不足以分解PPO/CE贡献，也未恢复精确前参数或实际有限步margin改变。episode平均loss不是梯度替代物。

## E1～E4合起来回答了什么

E1没有发现原静态完整输入的精确标签冲突，发现同特征候选，但不证明观测充分或所有teacher映射可实现。E2证明这批同特征候选类内结构分数相同，真正错误在类外排序；只换该类集合CE与point CE的梯度相同。E3证明部分最终模型在关键状态处存在静态监督聚合干扰，并保留B6无回报反例。E4进一步证明不能把这一普通负梯度现象直接归因于原实际Adam训练。

因此，本轮机制定位成立，统一失败原因与有效修复尚未成立。现在不能宣称“增加训练即可”“PPO抵消teacher”“换集合CE即可”“RL能修复BC”“新第三创新点已实现”。

## 下一项实验应承担的任务

应从“解释方向”转向一个明确、可证伪的干预问题：显式VQ/H/O引导是否能在跨配置学习中实际保护关键结构排序，同时保持既有整体性能。干预前必须明确当前冻结约束下究竟允许改变什么；本轮没有修改loss、优化器、架构、reward、critic、teacher或训练预算，也没有启动后续训练。

预注册对照必须至少保留同网络、同teacher、同预算的BC与无RL回报闭环监督对照，和原Full guided RL。若改善同样出现在监督方法，应归因于结构引导的学习作用，不能归因于RL独立必要。干预应保护事先定义的关键状态，而不是只为这72条诊断状态补规则；必须使用development范围的配置级划分并同时检查整体与最差flow约束。没有这种新增证据，学习层创新只能作为待验证机制，不能验收。

上述是下一项实验的科学要求，不是已经实施的干预，不增加第四条RL必要性路线，也不恢复开放式RL搜索。当前无须继续罗列新的RL角色；优先形成一项可审查的有限实验，再决定是否实施。

## 证据与正式状态

详见[实验结果](../artifacts/innovation_optimizer_audit/RESULTS.md)、[逐模型及采样恢复记录](../artifacts/innovation_optimizer_audit/analysis.json)、[可恢复性清单](../artifacts/innovation_optimizer_audit/recoverability.json)及[执行前协议](INNOVATION_OPTIMIZER_AUDIT_PROTOCOL.md)。本文件是在E4封存后的综合解读，不反称执行前预注册结果。

G1～G7=true，G8=false。历史No-Go、Learning/Amortization/Closed-loop Benefit和RL独立必要性结论不变。不创建V3、不进入8C-5、不写论文成果。历史4N N2_tests.json旧manifest不匹配仍保留披露，本轮未恢复原字节。
