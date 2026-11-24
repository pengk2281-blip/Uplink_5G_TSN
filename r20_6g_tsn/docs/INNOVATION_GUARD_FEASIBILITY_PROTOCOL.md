# E5-N1：显式结构排序方向保护的单一候选机制

执行前冻结，无新训练。E1～E4为定位依据，不改变已封存研究结论。只审查一个候选：将学习器提出的参数方向投影到teacher结构排序的一阶不下降锥。不是第四条RL必要性路线，也不是新RL架构或新reward/loss。

## 显式结构引导

冻结teacher G由Z/Y债务对exact O的服务向量差收缩而成，H及解析dominance继续独立hard mask。原normal/joint/stress全部7680训练状态中，枚举每个mask合法竞争动作j；仅当精确Fraction G_T-G_j>原高regret阈值1/20时保护。G同分/near-tie不强制teacher ID。不是只保护E2的72条错误，也不以模型输出选择保护条件。

保护条件为∇θ(z_T-z_j)^T d >= 0。它将债务与联合机会价值直接转化为优化方向约束，而不仅是网络输入。训练时可用exact O，部署policy接口仍为原features+H；本轮未实现部署或摊销验收。

## 固定样本与预算

仅三次原B0 teacher development tape完整恢复，校验全7680 features/mask/target/weight、原动作hash、物理事件hash及终点。没有新随机结果、learned-policy轨迹或认证访问。重算O得到全部训练状态结构分数。

只用B4/B5/B6、seed42/7/19、最终checkpoint6。原E4保存末次Adam算子为待审查方向，非重新计算完整历史目标。各模型完整参数Jacobian，以完全相同输入float64 bytes、mask、teacher/competitor index去重，保留原状态/配置及multiplicity。不同输入不合并；近零梯度不偷偷排除。单合法/H强制动作无需添加非平凡排序约束。

## 单一凸问题与固定算法

原方向u归一化。对非零margin Jacobian逐行归一化构成A，零行保留为零约束并统计。求min_d 0.5||d-u||² s.t. A d>=0。其对偶min_{y>=0} 0.5||A^T y||²+(Au)^T y，d=u+A^T y。

L-BFGS-B只用固定零初值，maxiter500、maxfun2500、maxls50、gtol1e-9、ftol1e-15，每cell最多60秒，超限记录未认证，不追加迭代或换solver。float64，单线程数值库。

数值认证要求max(-Ad,0)<=1e-7且max|y*(Ad)|<=1e-7；d-u=A^T y提供stationarity，y非负提供dual feasibility。solver success独立报告；不靠success标记代替KKT核查。记录范数保留||d||/||u||、原方向违反约束比例、投影距离、耗时、矩阵内存及零Jacobian。全部9cell均认证且保留比例至少0.05才通过离线可行性门槛；否则不支持启动训练，不修改门槛。

## 反例与边界

设计检查：单半空间解析投影；相反约束将对应维度压到0；零方向总可行但不能当作学习成功；dual/KKT公式；完全相同约束去重不改变保护集合。不同配置可能产生方向冲突，整个锥可过小；solver未认证不等于数学不可行，零方向始终可行。

该保证仅是一阶训练状态排序不下降：不保证有限步、greedy跨过边界、闭环SLA或未访问状态。没有参数更新，不是新训练方法已验证。即使可行，后续有限步机制还需单独审查；任何训练必须另行固定授权范围与对照，保留同等保护的BC和B6。若监督方法也改善，应归因于结构引导，不冒充RL独立收益。

本轮阶段是E5-N1设计/可行性审查，不进入8C-5。G1～G7=true，G8=false；历史No-Go保留；无V3、论文成果声明或开放式RL搜索。
