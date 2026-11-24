# Stage 8C-4N：N1预登记设计与N2有限学习机制审查

2026-10-06；课题《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。

本协议与configs/stage8c4n.json、执行源码先于任何N2策略更新冻结。N1是设计/实现准入，不是方法效果准入。继承4M：G1～G7=true、G8=false；S/R/adaptive RL No-Go不撤销；当前确定模型的核心性能增量搜索已停止。用户本轮明确授权通过N1后的独立有限机制实验，覆盖历史“本轮不训练”的阶段性限制，但不授权8C-5、V3或认证。历史文档、checkpoint、Z/Y、H语义、exact O及R20事件内核全部按哈希保护。

## 问题、最强反例与证据范围

问题改为结构引导学习、探索安全、轻量摊销和相对监督学习的闭环价值。Teacher的性能并非必须被超过。最强反例是纯BC已经足够；另一个是RL获益来自额外的on-policy teacher标签而非回报。因此除用户要求的B0～B5，再加入B3F与B6。预算结束若RL必要性不成立，停止新RL角色搜索；不通过结果更换loss、margin、配置、seed或模型。

沿用已经生成的development V2六个完整1280ms trace，不重新生成，不使用4M的分段随机p，不创建V3。按完整配置划分：train=normal/joint/stress；validation=phase/availability/recovery。三个训练配置覆盖2/4/5流负载，验证覆盖不同相位、3流和有限会话。这是已研究development范围内的新配置划分，不是未见认证，且只有各配置既有一条固定TB tape。相邻窗口不拆分，validation任何标签和回报不得更新policy。

## 基线、信息权限与动作接口

|编号|部署信息和约束|更新|
|---|---|---|
|B0|冻结F(Z,Y,H,O)，原B4规则/EDF tie|无学习，structured teacher|
|B1|基本物理/合同状态；物理合法候选+idle；无H特征、无VQ|PPO真实回报|
|B2|同物理信息+H hard mask/两H计数，无VQ|同PPO|
|B3F|H、异构Z/Y与报告状态、保守解析dominance mask|同PPO，仅feature，对照|
|B3|同B3F；无需O标签|PPO+显式VQ surrogate teacher CE|
|B4|同B3；部署无O|PPO+full teacher CE，静态teacher数据和自身轨迹标签|
|B5|与B4同student和mask；部署无O|纯BC，仅相同静态teacher数据，无回报|
|B6|与B4同student和mask；部署无O|on-policy distillation，自身轨迹teacher标签+静态数据，关闭回报|

B6用于排除“多查询自身状态的标签就是RL必要性”的错误归因。B4/B5/B6共享相同初始化、静态数据、优化器步数和总标签暴露数；其静态/自身标签比例与分布差异单独报告。B6不是完整带执行混合与聚合buffer的经典DAgger复现，只称on-policy distillation。B3F/B3/B4同student信息，区分普通feature和显式loss作用；B3/B4区分便宜VQ排序与exact O联合标签。不能把B2→B4全部收益单独归于VQ或CE。

Teacher只接收不可变公开Observation/Context、冻结ModelConfig。只可看到已生成包、已释放反馈、公开UL日历、deadline、receiver报告及合同债务；未来arrival/TB真值只由executor持有。teacher O=冻结optimized four-opportunity C-O2，精确Fraction。G(a)=Σ_i[Z_i ΔX_i(a)−Y_i ΔU_i(a)/T_i²]，Class B的Y不存在，action-dependent time不安全时mask。

Student的27个候选特征及27维候选池化输入在structure.py列出：物理年龄/slack/ready/attempt/pdu/资源/UL-CQF相位/已知队列/周期/ε/H_now,H_skip；Z、Y/T的有界和log归一化、Class A mask、time-safe、已报告miss计时与报告lag、已释放平均margin。B1/B2对应VQ位置置0；B1的H位置也置0。没有绝对时间、trace/config/packet/flow ID embedding、未来arrival、O坐标、O score或O graph。ID仅用于冻结EDF tie。27+27→32→16→1候选网络，double；零readout，中间编码器由seed固定。masked logits=纯learned score，**没有G+自由utility**。输入padding最多9action，超界拒绝。

## Hard safety与critical/free

单独的轻量H只遍历公开日历，不执行成功/失败分支。对每包计算最多可保留的合法attempt数H_now/H_skip，包含ready、最大重传、容量、严格下一CQF gate和交付deadline。tier0=now>0且skip=0（最后成功机会），tier1=now=2且skip<2（重传保存），tier2=其余。先取最低tier；tier0/1禁idle，只允许同tier；tier2允许候选+idle。冲突时无法保证每个紧包都被服务，H保证选择合法保护集合，不虚构同时服务。B1有意不采用这项保护，用作学习难度对照；所有动作仍受物理合法性约束。

B3F/B3/B4/B5/B6再用保守、无分支、无O标签的X/U区间检验解析strict dominance：当前强制发送的成功概率给X下界，单包独立剩余attempt给保守上界，U∈[0,end−now]；若一个合法动作的Z/Y加权下界严格大于其余动作上界，mask只保留该动作。它只保护可证区域，不声称识别全部dominance。它对B3F同样生效，且计入student推理成本。通过与exact teacher一致性测试检查充分条件，不能把teacher高分差当成硬数学dominance。

Critical=H tier0/1、解析certified dominance或唯一合法动作。High-confidence=其余状态teacher第一/第二合法G差>1/20。Free=其余near-tie，允许探索。H多动作critical允许选择保护集合内任何动作；teacher disagreement不自动是结构错误。硬边界始终保留，不能随annealing消失。C1原三流反例只作固定离线结构诊断，未加入训练/validation，按冻结fixed H-EDF continuation teacher的regret统计；不冒充DP最优值或泛化业务场景。

## 唯一guidance loss与RL目标

只开发加权action cross entropy：Lguide=E[w(s)(−log πθ(aT|s))]。Critical/high-confidence w=1；Free w=0.1。KL/ranking/margin不进行结果比较或搜索。B3的无O surrogate aVQ=argmax合法[Z_i+1_time_safe·Y_i/T_i]，idle权重0，EDF tie；这是显式标签先验而非把Z放入MLP就称guidance，也不把该短期surrogate称联合O。

B4：Lactor=Lclipped_PPO−0.01 entropy+λ_e·0.5(Lguide_onpolicy+Lguide_static)。λ_e=1−0.8 e/5，e=0,…,5，即1→0.2，训练前冻结。B3使用相同λ、仅自身轨迹VQ CE。B5用两份等量静态CE；B6同B4的两个CE但完全没有PPO/entropy/reward更新。B4与B6都有额外自身状态teacher查询，不能仅靠B4对B5差异证明reward价值。

实际环境signal=on-time delivery reward−mean released average channel−mean active Class-A released time channel/T；固定两个cost系数1。只在释放后记录，完成FLUSH后形成训练目标，不将G/O伪标签加到环境reward。用gamma=.99、GAE=.95；value MSE系数.5、PPO clip=.2、Adam lr=.001、eps=1e−8、maxgrad=.5、2epoch、128minibatch。该固定标量优化目标不是异构SLA全部可行的数学保证；Z/Y与time channels原递推保持，报告原单位并分别检查终点。

## 冻结预算和样本核算

三seed按42/7/19执行，全部七learned方法完整；每seed六episode，按train三配置顺序重复两次。每次独立业务债务reset，policy/optimizer继承。无warm-start；checkpoint=0/3/6，最终只用6，不能选择最好checkpoint。各方法相同策略参数、优化预算，额外value网络不部署。

Teacher六配置完整回放，静态训练dataset只含三train的全部UL状态。B4/B5/B6共享数据。B1/B2/B3F/B3不接收该exact teacher数据。B4/B6每个自身训练状态的exact label在整轨迹生成后再计算，训练actor当步也不读取O。B5没有自身环境探索，按对应teacher配置相同状态数更新。评估每个checkpoint×六配置，greedy，无policy更新，teacher离线审查在整轨迹完成后进行。

N_env同时报告own student training steps、共享teacher collection steps、二者相加；所有UL（包括idle/唯一mask）计步。label查询、标签暴露、optimizer steps、评估环境步数另报，不能省略teacher成本或把重复静态epochs当新样本。sample threshold=所有validation配置分别满足下面NI五指标。只在0/3/6检查；未达右删失，不能填写预算为已达，也不能把同tape重复等同独立traffic样本。B5环境样本数固定teacher collection，不能作有宽度的N_env learning AUC。Learning AUC统一以0→6注册更新预算归一化trapezoid积分，同时逐点报告真实N_env；是学习过程观测，不等同无限时间样本复杂度理论。

## Metrics和预设margin

终点：OT、mean positive average SLA excess、worst-flow miss、Class-A availability excess、SLA satisfied flow ratio；每配置、每seed、train/validation分别报告。全部生成分母、完整FLUSH、原始time horizon。三policy seed不当独立traffic认证；附描述性配对95% t interval(df=2)，不以多个包/窗口伪造大样本显著性。

NI adverse margin（绝对比例）：OT损失≤.01，average excess增加≤.005，worst-flow miss增加≤.01，availability excess增加≤.0001，SLA满足比例不降。首先报告逐seed逐config观测NI，再要求每配置seed配对adverse上95%界在margin内，才登记deployment NI；这仍只是development，不升级G8。

Catastrophic：OT损失>5pp、worst-flow增加>5pp或time excess增加>.1pp。分别统计相对teacher严重退化和相邻注册checkpoint真正回退；训练轨迹另外统计，不把初始差策略叫训练崩溃。数值NaN/梯度异常直接失败。

训练全程：Σ_t Z（packet债务）、Σ_t Y（tick债务）、最大/最终债务，released positive average cost、positive time cost（ticks）、实际miss/U、worst-flow/SLA满足比例。不能把Z/Y不同单位相加。BC无自身探索标N/A，0仅表示未探索，不是探索比RL更安全的物理证明。结构：H错误、last/retry错误、certified dominance错误、critical error（违反mask）、联合机会disagreement、高regret disagreement和C1 error；agreement不是终极目标。

闭环分布shift自然来自各policy动作；以冻结候选数/H数量/债务bin/已miss计时flow数量/attempt分布统计非空状态signature直方图，总TV、未见teacher signature质量、三等时段TV和high-regret错误，搭配债务曲线。另在teacher访问状态测open-loop误差，与自身状态closed-loop误差比较。不添加恶意场景。观察shift不自动证明compounding error，需长期债务和性能证据配合。

## 三类benefit与独立必要性审查

Learning：B4最终逐seed/config观测NI，且相对B1、B2、同信息B3F各至少一个注册过程效应成立：总样本减少≥25%、validation OT AUC增加≥2pp（各seed同方向达到）、positive average exploration cost减少≥25%（各seed）、OT跨seed std减少≥25%。teacher成本计入样本；0方差分母为N/A。分开报告B3/feature-only及O标签效应，不能claimVQ独立因果归因。多个过程指标为预注册机制证据，不作未经校正统计显著性宣称。

Amortization：B4/B5/B6分别审查；部署exact O调用0，所有六配置/三seed的seed配对NI上界通过；匹配状态mean latency speedup≥3，P95 speedup≥2。BC满足摊销也必须报告，不能将网络摊销归为RL独有。

Closed-loop / RL necessity：B4相对B5 **及B6** 在共同至少两个validation配置、三个seed均减少average excess≥.001，且五指标相对基线NI；对照在末三分之一有自然TV shift，B4的ΣZ至少减少25%，末段high-regret错误不增加。分别报告差异，即使三类benefit之一有正迹象，也不能忽略BC/B6已足够这一反例。正式RL方法准入还需B4最终安全和此独立reward必要性证据。欠缺则诚实No-Go/有限负结果，不再构造新角色。

## 统一成本测量与限制

六teacher配置各选24个等距非空公开状态，3次重复，单CPU/torch单线程/同warm-up。Teacher包含observer提取、完整exact O、规则选择；student包含observer提取、H/保守dominance、feature extraction、tensor assembly、network forward、masked greedy选择。匹配DTO计时把同次实测observer refresh成本平等加到两者，O标签不进入student计时。报告mean/P50/P95，不作真实RAN实时合规保证。参数量和double参数bytes、Python每调用tracemalloc peak分别报告；不冒充torch native allocator/完整process peak内存。

## 依据与可复核流程

PPO clipped surrogate依据[Schulman et al.](https://arxiv.org/abs/1707.06347)。演示与policy gradient结合的已有方法见[Rajeswaran et al.](https://arxiv.org/abs/1709.10087)，本轮不声称复现DAPG。监督学习的policy-induced distribution shift及交互标注反例依据[Ross et al.](https://proceedings.mlr.press/v15/ross11a.html)；该文正是加入B6避免把交互标签价值当RL独有的依据。这些论文不证明本系统、当前loss、λ或margin有效，本轮假设必须由运行检验。

顺序：完成源码/协议→N1 synthetic no-optimizer tests→common.freeze→preflight（全部通过）→run（有限N2）→benchmark→analyze→报告35问→review/seal。报告/绘图工具可以在运行后新增，但不得修改注册训练、loss、scenario、budget、analysis判据。若有工程错误，保留原凭证并明确更正原因；不能将其掩饰为按原协议完成。

最终G8保持false，8C-5/V3保持禁止，无论development机制结果是否积极；任何未来阶段变更必须独立审查。本轮若No-Go，题目“强化学习”的核心关键词证据必须重新评估，不再无限搜索支持证据。
