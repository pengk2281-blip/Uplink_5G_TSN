# E5-S1：投影工程修复通过及学习实验准入边界

2026-10-07。实验阶段记录，不是论文创新验收。E5-N1原失败记录及门槛不变；本轮仅完成同一问题一次工程修复，未增加训练或环境轨迹。

## 修复为何成立

封存A、u、2996个保护动作对、2305个policy参数及原门槛保持。原对偶与nnls(A.T,-u)的目标只差常数0.5||u||²，没有正则、rank截断或约束删减。本机已有NNLS专门求解器替换原通用L-BFGS-B；不是新学习方法。9模型各一次尝试，均在固定预算内完成，无retry/fallback。

独立核查全部9cell的primal feasibility、dual非负、stationarity和complementarity，均通过原1e-7门槛；数值约束违反pair数均为0。最大违反约5.57e-14、最大互补残差约7.02e-12。方向范数保留0.718～0.880，均超过原0.05门槛。原E5-N1未认证不能被改写成已认证，但新结果支持“原失败属于该求解实现/预算的局限”，不支持“此凸保护问题必然把学习方向压为零”。此结论仅针对当前9个冻结最终checkpoint及所用原方向。

每cell NNLS求解约2.13～3.49秒；A及转置已知内存合计约105.37MiB，其他workspace及峰值未测。时间不含原teacher、全部Jacobian构造、训练循环或部署推理。不能据此宣称整体成本可接受或摊销收益成立。

## 红队核查：参数范数非零是否只是无效空间移动

以下是在工程修复封存后，从原A和认证d直接计算的描述性派生统计，不新增成功门槛、不再求解、不作模型更新。归一化margin方向使用原1e-7容忍；它不是有限步margin变化、部署错误率或独立重复。

|模型|seed|2996保护pair方向严格正|保护pair近零|既定72错误pair方向严格正|错误pair近零|
|---|---:|---:|---:|---:|---:|
|Full guided RL|42|2979|17|69|3|
|Full guided RL|7|2976|20|69|3|
|Full guided RL|19|2980|16|70|2|
|BC|42|2984|12|70|2|
|BC|7|2984|12|70|2|
|BC|19|2983|13|69|3|
|无RL回报闭环监督|42|2980|16|69|3|
|无RL回报闭环监督|7|2979|17|70|2|
|无RL回报闭环监督|19|2980|16|70|2|

统计来自Ad；错误pair按封存E4实际选择与E5 pairs中config/index/teacher/competitor匹配。多数保护pair具有正的一阶方向，因而当前认证解不只是所有受保护排序的公共零方向。但存在2～3个既定错误pair方向近零；即使方向为正，也不保证有限步足以跨过当前错误margin。

## 对既定创新点的实际意义

现在已有一个可执行、可独立核查的显式结构引导候选：Z/Y和exact O的结构优势定义排序约束，H保持hard mask，求解器将原学习方向变为认证的一阶可行方向。VQ在这里决定方向可行域，而不仅是feature。

正证据停留在训练状态处的局部几何可实现性。BC及无回报监督同样通过，所以不能归因于RL回报或宣称RL独立必要性。没有training curve、sample efficiency、闭环SLA、泛化或teacher non-inferiority新证据，第三创新点仍未验收。

## 下一步实验顺序

继续训练前，先完成两个设计审查：

1. **训练早期可用性**：当前只检验最终checkpoint；初始化readout为零时，隐藏层margin梯度空间不同，最终非零方向不能推出初始化及中期同样可学习。需要另行冻结早期checkpoint与原梯度方向口径，防止保护机制在训练开始就锁住策略。
2. **有限步保护**：实际非零更新有曲率项，Ad>=0不保证原margin在有限步后不下降。用原状态及固定步长进行functional parameter probe，保留原模型文件和内存，不运行训练或环境；须在probe前固定步长、容忍与失败标准，不能以结果挑步长。

这两项不是新RL角色或新架构。未通过时，不启动训练；通过后仍需单独冻结有限训练预算、同等保护的BC/B6/RL对照及SLA门槛。既定72条错误只作诊断，不能替代全部原保护集合或配置级validation。

## 封存与正式状态

5项设计检查、8项结果检查通过，299项工作区绑定及8项运行实现绑定一致。详见[完整求解结果](../artifacts/innovation_guard_solver_repair/RESULTS.md)、[执行前协议](INNOVATION_GUARD_SOLVER_REPAIR_PROTOCOL.md)及[analysis.json](../artifacts/innovation_guard_solver_repair/analysis.json)。本文件是封存后的解释。

仅E5-S1离线工程可行性门槛=true；training_permission=false；G1～G7=true、G8=false。历史No-Go与Learning/Amortization/Closed-loop Benefit及RL独立必要性结论不变。无新训练、环境重放、held-out数值访问、V3或正式8C-5。历史4N N2_tests.json旧manifest不匹配仍保留披露。
