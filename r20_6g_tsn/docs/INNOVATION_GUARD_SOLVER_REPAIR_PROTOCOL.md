# E5-S1：同一结构投影问题的一次工程修复

执行前冻结，不覆盖E5-N1原失败或其预算。用户继续推进同一投影问题的计算可实现性，本轮不是新学习方法、第四条RL必要性路线或新训练。E5-N1 2996个保护pair、1364个teacher状态、2305参数、三个原模型及三个seed全部保持。仅使用封存NPZ，无teacher/learned-policy重放。

## 等价性而非修改目标

原对偶为min_(y>=0) 0.5||A^T y||²+(Au)^T y。

因为0.5||A^T y+u||²=0.5||A^T y||²+(Au)^T y+0.5||u||²，最后一项与y无关，故可直接使用非负最小二乘nnls(A.T,-u)。重建d=u+A.T y。A、归一化、u、保护定义和原门槛不变，没有正则、rank截断、约束删减或新loss。

## 单次修复预算

本机现有scipy.optimize.nnls，maxiter=3×2996=8988，采用该库标准预算；每cell独立子进程最多120秒，全部9cell最多1080秒求解wall budget。仅一种solver、一次尝试、无warm start或失败fallback，不依结果追加迭代。CPU float64，MKL/OpenBLAS/OMP线程设1。子进程隐藏窗口，超时终止仅本轮计算子进程。

安装版本nnls包装器没有向编译实现转发atol，因此不设置该参数，也不把库返回成功作为安全证书。核查封存输入与本机_nnls.py/编译实现hash，独立复用原quality()：最大方向约束违反<=1e-7、最大互补残差<=1e-7、stationarity残差<=1e-7、dual非负，方向范数保留>=0.05；全部9cell满足才通过原离线可行性门槛。原门槛未放宽。

记录库残差norm与||d||一致性、primal/dual目标及gap恒等式。NNLS未暴露实际迭代数，不能把maxiter当实际次数。记solver时间与进程总时间；矩阵/转置已知内存不等于进程峰值或完整训练成本。

## 设计检查与复核

真实cell前验证单半空间解析投影、相反约束坍缩反例、重复/宽矩阵处理、等价目标常数及KKT、原门槛对有违反候选仍判失败。复核直接重算全部9输入矩阵上的stationarity、primal/dual feasibility及complementarity，而不二次求解。原输入hash及输出证据封存。

若超时或库异常，记录该cell未认证，保留其日志，不重试或换算法。未认证不证明数学不可行；即使通过，也只解决冻结训练状态一阶方向的工程求解，不能认证有限步、闭环SLA、泛化、RL必要性或开启新训练。

G1～G7=true、G8=false；历史No-Go与E5-N1原失败保留。不创建V3、不进入8C-5、不改网络/teacher/H/O/loss/reward/critic，不写论文成果。
