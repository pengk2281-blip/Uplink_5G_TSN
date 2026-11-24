# Stage 8C-4J：Operating Region与学习性预登记

计算前冻结。只做开发诊断；无policy/critic/actor训练，无新VQ/reward，无认证访问。
G1～G7保持、G8=false。原O/H/Z/Y、业务合同、V2、4H/4I不变。

## 网格与可行性

1280ms固定时域。N_A=0,1,2，N_B=0,1,2,3，排除全零，共11数量点。
三个事先定义的相位：aligned0；aligned1024；class-separated(A0ms/B1ms)。
常开共33点；N_B=3的9个数量/相位组合另加最后一个B在[320,480)ms或[320,640)ms
事件激活两种模式，共18点；总51点。短时业务的period/deadline/SLA不变，
其余业务常开。不是Prospective V3，不改V2或认证。事件激活代表有限持续的周期会话。
三套诊断CRN编号0/1/2，packet/attempt键控；所有规则同环境。不是policy训练seed。

可行性针对固定p=.1 iid的期望有限窗SLA，非每个随机实现的hard保证。
先求联合理想无线与期望服务外界；单流不等同联合可行。
availability必要界：连续两失期概率至少p²乘以前一包失期概率；
每对内部连续失期强制一段与其他对不重叠的最小不可用时间L。
因此E[U_i]>=p² L [E[M_i]-2]^+，用于增强必要服务下界，不用启发式失败认证I。
内界使用当前cohort的ACK因果决策树凸混合。A优先首发/重传固定为q=p²；
其U用4I独立receiver验证的renewal上界。B用精确联合服务顶点优化共同余量。
LP只做可行性，无policy参数学习；浮点解必须转为有理权重并独立验算。
Gamma_L=max_w min_i((epsilon_i-E[M_i]/N_i)/epsilon_i,
 (eta_i-E[U_i]/H)/eta_i)。只称已认证见证余量下界；另给容量外界，不冒称完整边界距离。
Gamma_L>0.1为F，0<=Gamma_L<=0.1为B，外界反证为I；不能证明则Unresolved。
F/B阈值沿用4I容忍预算标准。不保证三个区都会有非平凡样本。

## 全轨迹规则与FNT

每个F/B点跑EDF(B0)、H(B1)、Z+H(B2)、Z/Y+H(B3)、Z/Y+H+O(B4)，每组三CRN。
I点只跑完整B4原序列作过载/DFR诊断，不用于主收益证明。
原指标分母与deadline/late/undelivered语义不变；无A时time指标为N/A，不伪造0。
FNT/策略可分离须F/B+多H动作自然出现；同一对规则在三序列均出现至少一种
SLA相对epsilon/eta越界或worst/excess>=0.5pp方向差，按期损失<=1pp。
这是完整运行策略差异诊断，不是RL收益。不挑某个结果获胜点替代网格。

## ALW调查：全轨迹取样，非孤立根挑选

在F/B的B4第0序列中，对所有>=2 H动作且exact G并列的窗口建立完整抽样框。
根窗口由SHA256(grid_id|tick|4J-sample)前64位<2^64/8选择，约1/8。
选取规则先登记，不依据后缀标签、不重选时刻；所有帧和激活阶段均有覆盖机会。
保存根私有executor快照，actor只收到原因果DTO。
每根枚举全部H合法动作，三套未来CRN，保留已开始attempt前缀，统一B4续跑至FLUSH。
ALW：同一替代动作在三CRN都改善同一个约束primary>=0.1pp，其他primary不恶化，
按期损失<=1pp。delta为比例单位.001；无A排除time指标。
ELR分区报告确认数量/全UL的下界、抽样估计和未标注窗口上界，绝不伪称全体精确普查。
I的ALW不枚举，ELR记未识别、给结构上界；I不是主学习准入。
主准入不靠根标签：同时要完整规则稳定失败、重复ALW>=8，至少2网格点重复同类型，
并有合法当前信息的可解释sign规则在leave-one-config-out比较中>=70%且较训练多数+10pp。
只用Z/Y/H/O/class/retry/margin等可解释变量分类，无embedding、无诊断神经网络。

## 简单规则与RL准入

如完整轨迹显示重复约束再分配失败，才运行固定released-margin+H对照：
仅用已释放M/N-epsilon在同一H集合中排序；无未来业务停止时刻。
不改VQ，不搜系数，不根据结果调规则。未读报告不能补真值。
Need/Freedom/Controllability/Predictability/Scale五项同时成立才允许8C-5问题定型；
本轮绝不policy训练。若简单规则解决，则Need/Scale对RL尚不成立。
只有学习区准入成立才设计V3；V3必须覆盖F/B/I，不能只有正结果区域。
无ALW或证据不足时区分“未发现”和“已证不存在”；不能把有限网格当全部6G-TSN。
