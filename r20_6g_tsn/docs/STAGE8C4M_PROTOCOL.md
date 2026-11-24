# Stage 8C-4M preregistration — 2026-10-06

题目保持《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。G1～G7持续审计，G8=false。
本协议先于全部4M结果冻结。不训练policy、critic或actor，不建立V3，不访问认证trace语义。

## 已有结论与待检验假设

4L静态Route S/R=No-Go。3个ALW-CC/DAW-CC集中于同一Boundary配置，margin+H覆盖3/3。
该证据不支持新的静态复杂RL；也不证明未知环境必然需要RL。
本轮检验隐藏信道统计是否形成可重复适应缺口。流量/相位已生成后可观察，未必形成未知模型缺口。

## 范围与冻结矩阵

四个既有业务父配置：A1B1-aligned0-continuous、A0B3-aligned0-480、
A0B3-class-separated-640、A1B3-class-separated-480。
每个包含nominal(0.1/0.1/0.1)、low-high-low(0.05/0.20/0.05)、high-low-high(0.20/0.05/0.20)。
总时长1280ms，切换为H/3和2H/3整数tick（约426.667/853.333ms）。
另外三个p=0.1的traffic-only control：因果活跃集变化、会话进入退出、业务生成相位重对齐。
具体私有生成清单冻结于grid.json。相位变化只改变业务生成，不改变CQF相位/UL/HARQ/协议。
15配置×CRN{0,1,2}×5控制器=225完整FLUSH回放。无事后选择或追加tape。

概率范围是研究不确定性假设，不是标准规定、真实6G实测或新合规保证。
冻结正式p=0.1模型/旧结果不变。本轮另设条件独立分段概率的诊断wrapper；
G1～G7有效不等于它们自动认证新增非iid诊断分布。

## 物理执行与信息边界

随机uniform按(配置、CRN、packet、attempt)固定，TX_START时按真实当前p锁定结果，DECODE时消费一次。
不能在packet generation或decode时选择regime。控制器不会看到uniform/未来arrival/未来切换时刻。
C1只接收当前p标量，四机会推演内按当前p固定，不偷看下一regime。
O数学/四机会/后续H-protection EDF不变；只有O的belief model副本的p输入变化。
H不依赖p，G4物理config保持原件；报告125μs与FLUSH不变。

## 控制器

C0：冻结B4 = Z/Y+H+exact O，belief p=0.1。
C1：相同B4，当前真实p。是regime-aware结构参考，**不是全局最优上界**。
C2W：同结构，最近64个已释放ACK/NACK，Beta(1,9)先验，p=(1+失败数)/(10+样本数)。
C2E：同结构，ACK/NACK EWMA，alpha=1/16、初值0.1；转成分母至多1000的Fraction用于数值计算。
估计只消费released feedback，ACK和NACK均计数，不重复消费，跨切换不oracle reset。
H：同p=0.1机会mask，EDF合法动作，无Z/Y guidance；用于隔离VQ自身的隐式适应。
Beta/EWMA是预登记简单baseline，不优化它们的参数，不能称全体因果控制最优。

## 指标与准入

向量效应：OT增加、positive SLA excess减少、SLA满足比例增加、worst-flow miss减少、availability excess减少。
AG=C1−C0、RAG=C1−C2（cost方向取反）；保留负效应，不把C1当理想最大值。
本轮AH仅指C1相对已登记简单控制的剩余参考headroom，不是RL全部可能性能上界。
stable：同一primary在3个CRN全部至少改善0.001；OT下降不得超过0.01，其他primary不得恶化超过0.001。
ALR：上述AG成立且相对C2W、C2E均有同一primary的stable剩余；还须至少2个非静态配置重复。
primary={average_excess,satisfied_ratio,worst_flow_miss,time_excess}，无ClassA时time=N/A。
这仅是有限诊断准入，不是统计显著性检验。三tape不可外推所有环境。
若没有stable AH，不启动最优系数/目标预测模型，报告这些为未具备准入/N/A，不能假装证明数学不可能。

## 历史价值与恢复

比较constant0.1与released-feedback估计对真实当前p的MAE、nearest-regime分类准确率；
这是离线标注，真实p不得成为C2输入。历史估计变准不等于动作改变/性能提高。
新反馈估计到|p_hat−p|≤0.03且连续8次decision保持为估计恢复；不是SLA恢复。
SLA recovery采用64ms非重叠bin，C0/C2与同配置C1比较：OT差≤0.01、worst/SLA excess差≤0.001，
连续3个有效bin达标才记相对结构参考恢复；无足够连续bin/观察期结束标为右删失。
债务lag=切换后第一次released正债务增量距切换时间，记录已存在债务，不当作regime detection。
overshoot=区间最大raw Z/Y减切换时last-known债务（下截断0）。Z单位packet，Y单位tick分别报告。

## 解释限制与停止

traffic-only的C0/C1应逐动作完全一致：它们同p且同因果业务状态。C2若更差是估计噪声。
若三层控制动作一致或简单适应关闭全部注册gap，则E4，无V3、无8C-5训练准入。
若AG/RAG成立，仍须History/Predictability/Control/Scale等证据；本轮不训练policy或自动创建V3。
不扫描新的tradeoff系数以制造gap。只有AG/AH先成立，才允许进一步独立预登记有限系数诊断。
无AG时不得声称已经穷尽所有adaptive policy结构。
