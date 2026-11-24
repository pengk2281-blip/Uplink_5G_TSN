# 原VQ引导PPO完整更新观测方案 v1

2026-10-07。对应原第三创新点的机制完善，辅助原第二创新点归因；不设新研究方向。当前只批准设计、只读证据核对和合成接口检查；原训练停止锁仍有效。

## 唯一问题与固定对象

在既有6G-TSN事件模型、原Z/Y-H-O teacher与原B4 PPO中，指导信号在真实更新中是否保留关键结构排序，并如何对应自身闭环动作与合同结果？

本方案仅观测原协议，不寻找更优teacher或训练超参数，不改架构/loss/reward/critic/VQ/采样/优化器/合同/资源日历。B5 BC和B6无回报闭环蒸馏用于区分监督指导、自身状态分布与RL回报。旧B3F/B3证据用于区分feature与指导；本方案不重跑这两个方法，故不能独自补出全部VQ因果消融。

原实现与参数以[4N配置](../configs/stage8c4n.json)和`rl_training/stage8c4n_learning.py`为准。当前[观测配置](../configs/mainline_update_observation_v1.json)的`future_replay_authorized=false`、`training_permission=false`。编制方案和接口不解除E5-A1的No-Go。

## 原目标必须逐项保留

- B4：L_policy=L_PPO+λ/2·(CE_own+CE_static)。L_PPO包含原entropy项，value loss不进入policy梯度。
- B5：L_policy=(CE_static_A+CE_static_B)/2；没有自身环境回报与自身teacher CE。日志仍记录λ，但它不乘BC目标。
- B6：L_policy=(CE_own+CE_static)/2；没有PPO、entropy回报项。日志λ不乘B6目标。
- λ按episode索引0～5精确沿用1、0.84、0.68、0.52、0.36、0.2的原浮点计算，不重写数值。

teacher数据相同不等于有效CE系数相同。B4静态项系数从0.5降到约0.1，B6固定0.5，BC两静态项合计1。这是原方案的实际差别，不是已证实的失败原因；本观测不调整系数。

## 必须补齐的观测

### 每episode的公共输入和环境结果

保存自身轨迹的numerical features、present/mask、动作身份/索引、oldlogp；原公开obs/context对应的Z/Y、合同、watermark、packet deadline/ready/attempts、H与资源时刻；post-trajectory teacher标签、权重、精确G分数与最优集合。源记录与原feature/mask逐一绑定。

原r、vector cost的释放时刻、avg/time通道及time mask、实际signal、value输出、原GAE/归一化advantage和targetv完整保存。不可用接收器真值补观测，不把exact O输入student；评估器已有私有TB只用于原环境执行与CRN，不能进入策略或更新输入。

episode起始/终止policy/value/optimizer/RNG/计数保存；原随机排列、own batch索引、两个static batch索引按实际消费顺序保存。空队列、单合法、多合法、原critical/free标签均保留，不能只保留72条诊断错误。

### 每个实际policy更新

在同一更新前参数与同一原batch上记录未加系数的g_PPO、g_ownCE、g_staticA/B，原加权完整梯度g_total、实际裁剪梯度、实际前后policy参数及Adam一二阶moment/step。统一参数顺序与各shape绑定。

实际`loss.backward()`和`opt.step()`必须仍按原协议各执行一次。观测梯度只能以不改变RNG、参数、梯度缓冲和计算目标的方式获得；额外梯度不能累积到实际更新。观测不得选择方向、调整步长或用拟合的Adam公式替代原step。

保存该实际batch与所抽静态batch的更新前后masked logits、mask、动作ID/deadline及精确G，关联point-label agreement、G最优集合agreement、regret及原>1/20阈值。唯一合法动作、teacher多最优和精确logit平局单列；部署仍用精确最大值、deadline/ID，不新增平局容忍。

### checkpoint与闭环

只保留原0/3/6节点和原六development配置；逐flow保存OT、正SLA excess、worst-flow、availability和Z/Y。训练随机策略与评估greedy分别报告，teacher状态与student访问状态分别报告；静态batch动作变化不直接归因于终点SLA。

## 接口与当前实现范围

`research/mainline_update_audit/witness.py`已实现独立、只读的更新见证验证接口：校验原目标加权、裁剪、Adam moment及实际Δθ的一致性，拒绝缺失字段、错误顺序、BC混入PPO等。它接收已记录数组，不运行网络、不求训练梯度、不调用optimizer，也不改传入数组。

此接口尚未挂入冻结Learner；没有原协议重放执行入口。接口一致不认证数据真实来源。完整观测需要另行完成只观测的适配层，并由独立实现从绑定的原输入/参数重新计算目标与梯度，而非直接信任提交的分量。

目前设计检查仅使用2维数学数组，不是2305参数policy，也不产生环境步或policy更新。合成检查结果不能充作学习或训练安全证据。

## 未来重放的有界预算与一致条件

仅在明确解除原训练停止锁、批准本具体观测重放后执行：B4/B5/B6×seed42/7/19，各原6episode、2epoch、minibatch128，240policy更新/组，共2160次。不追加seed、episode、step、teacher重放或最佳checkpoint选择。

复用原7680条teacher数据；B4/B6共36条自身episode、92160环境决策。原9模型×3checkpoint×6配置为162条greedy评估轨迹、414720环境决策。以上是未来上限，本轮实际执行均为0。BC训练没有自身环境轨迹。标签O与离线审查计入计算预算，新增teacher collection为0；原teacher收集成本仍披露。

每组600秒、执行合计5400秒；独立只读复核另5400秒。每组观测文件≤256MiB，全包≤3GiB。一次尝试，超时/超容量/不一致即停止该后续执行，不重试、不简化记录、不加预算。

原每episode policy前后hash、轨迹action hash/终点、累计updates/exposures/queries，以及0/3/6 policy/value/optimizer/RNG必须与原凭证对应。运行时间不可要求相同。新checkpoint序列化文件可能有容器差异，应比较规范化state/tensor/RNG内容，不能仅比较文件名或容器hash。

原没有保存逐batch中间参数，即使episode与checkpoint一致，也不能宣称历史逐batch记录被逐字恢复。合格称谓为“与现存凭证一致的原协议观测重放”。若不一致，不挑选接近的轨迹作为原训练证据。

## 独立复核与解释限制

1. 复核全部2160个更新，不抽最好seed或保护状态。由独立实现重新计算各分量、加权、clip和Adam delta，数值tol为abs1e-10/rel1e-8；该tol仅工程一致性，不改变原margin/性能门槛。
2. 见证必须链接完整batch、采样、源代码、参数布局和RNG；缺失来源或未实现独立目标重算即不能接受真实更新归因。
3. 区分负梯度、实际Adam delta和有限步margin/动作。Adam有moment和平方项，不能把分别代入的组件delta相加称为独立贡献。
4. 组件对实际delta的内积是局部目标对齐诊断，不是RL净收益因果估计。B4/B5/B6差异还包括参数位置、自身状态与CE系数。
5. 重放不改变算法，因此即使全部通过，也只补机制证据；不会使旧Learning/Amortization/Closed-loop或NI失败变成成功。无额外对照干预时不能认证RL独立收益。

## 后续决定

完整观测通过且发现跨seed/config重复、与关键动作恶化一致的具体原方法缺陷，才形成一项明确的完善提案；必须说明唯一变化与BC/B6公平对照，再单独冻结实验。若未发现、结果矛盾、BC同样出现或缺陷无法由原信息定位，则如实保留，不另造RL路线。

本方案不创建V3、不进入正式8C-5、不访问认证数值。G8_original=false、G8_claims_closure=true保持。
