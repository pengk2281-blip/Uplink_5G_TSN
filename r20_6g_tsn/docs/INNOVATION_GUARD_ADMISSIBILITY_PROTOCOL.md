# E5-A1：初始化/中期与有限步审查（执行前冻结）

本轮是同一保护候选进入训练前的设计审查，不是正式Stage 8C-5。原teacher、H/O、模型、loss、reward、critic、2996个保护pair、1364个训练状态保持。无新训练、环境或认证数值访问。继承S1完整封存输入及本机solver实现hash，冻结此协议、配置及源码后才运行真实检查。

## 早期方向与可预测失败

原checkpoint0无optimizer state且readout为0，隐藏层margin Jacobian空间不同于最终checkpoint。用原7680条静态teacher加权CE负梯度作为初始方向，归一化后其正系数不影响方向；它不是完整RL首步，不包含PPO、闭环teacher项或Adam首步预条件。B4/B5/B6各seed初始policy字节必须相同，3个代表解映射为9个明确alias，不能当9次独立重复。

checkpoint3采用该模型保存post-step moments计算的原Adam代数向量，同S1口径，归一化。此时检查全部9个模型，故12个唯一求解cell、18个名义结果。全部2996个完整参数Jacobian重新计算，不用最终矩阵代替。

同一NNLS算法，一次尝试，maxiter8988，独立隐藏子进程最多120秒（含本cell读取/Jacobian/方向构造），无重试或fallback。沿用KKT违反/互补/stationarity容忍1e-7及范数保留0.05；另要求至少一个保护pair的归一化margin方向>1e-7，避免只保留不影响受保护排序的参数方向。所有18个名义结果必须通过，才满足本轮early必要条件。未认证不能称坍缩；仅认证解而保留不足才支持当前探针方向被阻断。

## 有限步探针与对照

仅原9个最终checkpoint6：复用S1认证单位方向d，以原末次Adam向量范数r恢复候选δ=r d；对照为原末次Adam向量。三个固定multiplier为1、0.5、0.25，9×2×3=54个功能式parameter probe。原Adam向量在最终参数处是候选方向，不冒充历史有限步。

torch.func.functional_call在临时参数字典θ+αδ上评估原teacher features与mask；不调用optimizer.step、不保存扰动checkpoint，原policy/value/optimizer/RNG及计数必须保持hash一致。未产生新teacher/learned-policy轨迹。

对每个保护pair计算m=z_T-z_j、Δm=m(θ+αδ)-m(θ)。Δm<-1e-10视为有限步下降。记录各配置下降数、最坏下降、正/近零pair数以及实际变化减一阶预测的最大余项。全部9×3候选探针都必须零下降；原方向对照仅描述，不作候选成功门槛。不能因结果选一个较小步长、不追加backtracking、不改变容忍。

同状态/同batch计算基线与探针，分数使用原logit margin而非CE/greedy替代；没有全量packet-ID/deadline元数据，因此不虚构部署greedy或SLA变化。一阶预测沿用原Jacobian norm与A、对应归一化方向和r；α一并入单位。

## 检查与解释

设计反例：一阶导数为0的−t²在有限步为负；功能式探针不能改变原模型；零扰动应与基线相同；原步长尺度重建正确；严格有限步门槛拒绝实际负margin。

审查后复核全部早期KKT/Jacobian与54个有限步数值，封存证据。early和finite同时通过也仅是必要条件，不自动授权训练，不证明学习曲线、SLA、泛化或RL独立必要性；任何失败均不进入训练，保留S1最终一阶认证成立的原结论。

G1～G7=true、G8=false；历史No-Go保留。没有新policy训练、参数持久更新、额外seed、环境随机结果、held-out、V3或正式8C-5。
