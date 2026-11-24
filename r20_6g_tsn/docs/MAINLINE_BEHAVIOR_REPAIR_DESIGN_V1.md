# 原结构指导更新接口：有限行为约束与完整回退设计

2026-10-08。回应“完成这项修复设计”。**交付为一项冻结的前瞻修复规格及无研究数据设计检查；没有求解真实候选、修改原Learner或开始训练。**

## 1. 要修复什么

研究链仍是：6G-TSN事件及异构合同 → Z/Y → H/O及结构分数G → 原teacher CE指导PPO → 策略行为 → 闭环SLA。

已有全量复核发现：原梯度/moment推导更新首步新增错误3653次、纠错62次；中期5280次greedy选择不变而期望结构regret上升。旧聚合候选对应7168次，实际纠错为0。BC和无回报B6也发生相关问题。这些是重复状态出现数，不是独立交通样本，也不是历史更新后权重的直接记录。

**缺陷位于结构指导到有限参数更新的传递接口。** 降低平均CE、保持最大概率动作或改善全部teacher成对margin，都不足以证明探索风险不增。G仍是冻结teacher的有限结构目标，不代表全局长期最优价值。

唯一修改位置是：原Adam产生提议之后，策略与价值网络提交之前。模型、合同、teacher、Z/Y、H/O、27+27输入、present pooling、两层Tanh、零读出初始化、PPO/CE、reward、critic、λ及Adam超参数均保持。此接口本身属于方法变更，不能称为纯日志修正。

## 2. 固定状态与信息权限

采用原7680条teacher状态、2996个protected pair，以及B4/B5/B6×seed42/7/19×checkpoint0/3的18个边界。保持原global_index、配置、标签、权重、动作ID、deadline和原数据绑定。所有状态进入验收，不挑易纠错的状态或seed。

原critical标签在这7680条中全部为真。6044条单合法、6221条合法动作G同值是原数据性质，不能据此重新定义free区域。恒等风险可以代数证明为0；它们仍计入完整覆盖，不能用其正确率掩盖1459条有结构区分的状态。

训练/离线检查可读取已封存的exact O导出的G、ΔX/ΔU及原Z/Y。student在线仍使用原公开features、present、H/action mask及网络。**在线exact O调用为0，不增加teacher接管，也不把未来结果输入policy。**

## 3. 前瞻行为合同

合法集合记为A_H(s)，其中包含原action legality、H最后机会/重传保护以及原解析dominance。沿用原精确分数：

\[
G(s,a)=\sum_i\left[Z_i\Delta X_i(a)-Y_i\Delta U_i(a)/T_i^2\right],\qquad
R(s,a)=\max_{b\in A_H(s)}G(s,b)-G(s,a).
\]

teacher最优集合A*(s)由精确G定义，不限于原单标签。部署动作a_θ仍为精确最大float64 logit；仅在精确平局时按原deadline、packet ID选择，不引入数值平局容忍。

每次提议均以**本次更新前**状态为安全基线，要求：

1. 原mask、H、最后机会、重传保护及dominance合法性保持。
2. 全部7680条的R(s,a_new)≤R(s,a_old)。原正确动作保持在A*；原错误允许变好或保持，不能变坏。
3. 原critical状态的理想softmax期望风险E_θ(s)=Σ_a π_θ(a|s)R(s,a)和高regret概率P_θ(s)=Σ_{R>1/20}π_θ(a|s)均不增加。
4. 原运行softmax传入multinomial的二进制权重，精确归一化后也分别满足上述两项风险不增。理想softmax证明不能替代这一检查。
5. 原同batch完整policy目标有限值不升。B4的value目标另外不升；不得用value下降抵消policy恶化。BC/B6没有value更新，保持原样。
6. 实际存储参数位移满足0.05‖δ_Adam‖≤‖d_actual‖≤‖δ_Adam‖。用精确二进制有理数比较平方范数，不能仅检查求解变量u。

这是一份**新设计的合同，不是旧验收门槛的修订**。旧全pair margin不降及逐步纠错的候选结论保持No-Go。原2996个pair仍全量报告1e-10下降情况，作为旧判据对照；它不替代这里的动作和分布证书。

从旧门槛转为“行为风险逐步保护、原固定窗口内实际纠错”属于明确的前瞻差异。目前仅在本设计中冻结，未被采纳为原方法的执行准入条件。

## 4. 唯一候选构造器

保持原policy完整目标L_v(θ；batch)，先在复制状态上按原梯度裁剪与Adam规则计算δ_Adam及预测moments。B4同时计算原value Adam提议；它不参加新的联合搜索。δ_Adam=0、输入不匹配或原目标非有限时停止，不寻找另一个初始化。

令r=‖δ_Adam‖，u=d/r，u_A=δ_Adam/r。在2305个原policy共享参数上求一个非线性约束问题：

\[
\min_u\ \tfrac12\|u-u_A\|_2^2
\]

约束包含第3节的有限风险、原完整policy目标及0.05≤‖u‖≤1。它是最接近原Adam提议的**更新构造目标**，不替换PPO/CE训练loss，也不增加可调loss权重。VQ直接决定R与风险约束；H决定合法域；O提供已封存的联合结构评价。

为避免将不可导的greedy操作放入求解器，对每个状态预先定义：

\[
B_s=\{a\in A_H(s):R(s,a)\le R(s,a_{old})\}.
\]

固定安全见证动作q_s为更新前B_s中最大logit动作，沿用精确平局规则。施加ℓ_{θ+ru}(s,q_s)≥ℓ_{θ+ru}(s,b)，所有b∉B_s。其他B_s动作可以超过q_s，因此并不强迫复制teacher单标签。

这是行为保护的保守充分条件：若出现见证与坏动作精确平局，求解约束本身未保证平局赢家安全，**最终精确argmax检查必须拒绝选坏动作的结果**。若找不到这种见证约束下的候选，也不能断言其他行为安全候选不存在。

具体算法冻结为本地SciPy1.15.3的SLSQP，唯一初始化u_A，maxiter=20、ftol=1e-9。目标和约束采用解析Jacobian；网络使用原float64 functional forward、原present pooling和mask。按原global_index分块生成约束，不能对非法但present的候选改聚合。

每次提议都在当前复制参数上重算原batch梯度和有限约束Jacobian，不把旧checkpoint的J当作新参数位置的导数。窗口内oldlogp、adv与value target沿用该episode入口按原规则一次生成的值；Adam bias correction按实际已提交step计算，不按包含拒绝的计划位置伪造moments。

每边界一次solver调用；最多64个不同参数求值、24次约束Jacobian求值。缓存同一参数点的函数/Jacobian；分块前向和反向次数另行完整计数。内部迭代是这一固定求解调用的一部分，不能挑中间点作为成功候选。**不多起点、不改solver、不重复旧LP、不做外部缩步或倍率扫描。**

SLSQP的ftol只控制搜索停止，绝不是安全容忍。只有其单次正常返回的最终候选进入独立有限证书。异常、预算耗尽或非成功状态登记“未找到可认证候选”，不把局部求解失败当作数学不可行证明。

密集约束可能耗时或超内存。规格不是保证能在预算内运行的声明；真实实现前必须核算工作区与Jacobian峰值，超过2GiB即停止，不删保护集合。共享参数能否同时满足安全、原目标和有效进展，仍未知。

## 5. 数值证书与进展分类

最终证书使用**实际float64存储参数再次前向所得logits**，而非求解器约束残差。G与greedy regret用Fraction精确比较。原policy/value目标用原计算返回的有限float64值直接比较，不加安全宽限；这证明登记实现的标量不升，不是实数网络的形式化验证。

理想softmax风险使用Decimal正确舍入exp及向外舍入区间运算。先以80位计算，只有区间重叠时按预定160位复核；仍重叠即UNRESOLVED_REJECT。不得增加精度寻找有利结论。

当合法logit的精确相对差完全相同，或所有合法动作R=0时，可代数证明理想风险恒等。非恒等变化不能因小于1e-10/1e-8就视为安全。这些原诊断尺度只用于旧记录一致性，不提供风险增长额度。

原运行softmax的实际二进制权重，按Fraction.from_float归一化并计算名义采样风险。它核对传入采样器的概率语义，不宣称已证明multinomial内部随机实现的位级分布。理想区间和二进制权重两项都必须过关。

本轮提供的是独立于网络的区间语义参考实现；**尚未接入原Learner或验证真实候选**。区间结论条件于返回的logits，不包含网络实数误差、未见状态或闭环SLA保证。

入口错误集合E_0按该检查窗口入口greedy R>0固定，不能随训练删除困难错误。候选分类：

|分类|判定|允许解释|
|---|---|---|
|UNSAFE / UNRESOLVED|任一安全项失败或数值未决|拒绝，不能提交|
|SAFE_NO_PROGRESS|全安全但E_0理想或二进制名义期望regret总和无严格下降，或相对logit全恒等|不作为有效更新；拒绝本修复提议|
|SAFE_PROGRESS|全安全、非退化，E_0两种期望regret总和均严格下降|可提交的分布进展，尚不能称实际纠错|
|SAFE_CORRECTION|满足SAFE_PROGRESS，且至少一个入口正regret状态成为0，入口错误greedy G-regret总和严格下降|有限实际纠错，仍不是SLA收益|

E_0为空时纠错指标为N/A，不能记零或声称学习成功；本已注册18个入口都非空。共同bias、零更新和仅改value均不能以参数hash变化冒充有效policy更新。

窗口期限为原一episode的2×ceil(2560/128)=40个**计划位置**，包括拒绝位置。若期限内没有SAFE_CORRECTION，则本接口在该窗口失败，即使很多次分布进展也不延期。当前没有新增40步轨迹。

## 6. 完整接受与回退事务

原Learner先opt.step再vopt.step，并在抽样及loss构造时推进rng和teacher_exposures。因此真实适配不能只回滚policy参数。

待适配payload必须包括：policy/value参数、buffers、grad、模式；两套Adam state及param_groups；Learner采样rng和action_rng；Python/NumPy/Torch全局RNG；optimizer_steps、teacher_exposures及其他提交计数。引用、dtype、shape和Adam每参数step也要检查。

接受流程只在临时复制品中产生policy候选、原moments与B4原value候选，完成全部证书后一次替换完整payload。policy moments仍按原梯度预测，不清零、不伪造为修正位移的反推量；它们以后可能继续冲突，应记录为失败风险。

拒绝或任意异常时，全部学习payload与提议前一致。attempt/reject计数、失败日志和预排plan cursor属于独立审计记录，推进一次并保留，不随回退删除。真实原子替换失败时必须恢复全部payload；未来需要对真实张量/优化器适配做故障注入测试，纯状态机测试不能替代它。

采样计划由原rng复制品预先生成原episode的40个位置，包括原randperm、demoids及BC第二组IDs。plan cursor每次尝试推进一次，不重抽样，也不把拒绝位置追加到末尾。每位置记录完整采样摘要及尾RNG状态。

拒绝位置不推进Learner中已提交rng。后续位置仍从不可变计划读取；接受时提交该位置预排尾RNG。因此接受时可能跨过此前拒绝的采样段，这是公开规定的提交语义，不能宣称仍复现原连续无拒绝训练。下一episode的计划使用独立planner尾状态；两套状态分别封存。

optimizer_steps仅统计已接受的policy更新，不能等于计划位置数。λ按原episode schedule，不按接受次数延长。teacher_exposures统计提交计数，同时另外记录**全部实际读取/审计暴露量**，拒绝时不能将资源消耗抹成0。action_rng在仅离线更新时不变，不把它替换成teacher动作流。

伪代码：

```text
freeze original inputs, entry E_0, immutable sampler plan and source hashes
for position in the original registered window:
    audit.consume_once(position)          # 永不重新抽样
    before = snapshot_all_learning_state()
    shadow = clone(before)               # 原Learner不参与提议
    predict original gradients, Adam moments and value proposal on shadow
    solve the one frozen finite-behavior candidate problem
    certify actual stored logits, greedy G, both sampling risks, objectives, norm
    if unsafe, unresolved or no progress:
        assert live_state == before; record rejection; continue
    atomically publish the entire certified shadow payload
    on any publish failure: restore before; record failure; stop
at fixed deadline: require a real entry-error correction, or stop this repair
```

## 7. 分阶段执行规格与停止条件

**A（本轮）**：完成规格、反例检查、事务状态机检查、原证据绑定和封存。所有真实network/gradient/solver/update/environment/teacher/O调用为0。只完成设计，不把候选或事务适配标成已实现。

**B（尚未执行）**：实现唯一构造器及真实事务适配，再对完整18个原边界各作一次有限提议。固定7680条、2996对、原batch及原Adam状态，不重建新环境、不搜loss/seed。所有边界需获独立SAFE_PROGRESS或SAFE_CORRECTION证书；任一未决/失败使整体不得进入窗口。

B的预算规格为每cell300秒，其中solver最多120秒；执行总5400秒，独立复核另5400秒；worker峰值2GiB、输出256MiB。准备、前向、反向、solver和证书均计时/计数。外部监督器硬终止自己创建的进程，内部逐块检查期限。一次尝试，零自动重试；超时保存已完成正负单元，不追加预算。

**C（条件性，尚未准入）**：B完整通过后才考虑原位置1—40与121—160的窗口验证。每方法/seed仍在原240位置总预算内，不新增步长或延长λ。每窗口保护所有已接受步骤，并达到实际纠错；全部拒绝、40位置未纠错或共享参数冲突均停止。此阶段会产生真实参数更新，不能由“设计完成”自动授权。

**D（条件性）**：C通过后，才可能在原development split做闭环和RL独立贡献检验。保持原4N non-inferiority、worst-flow、availability、seed与收益门槛。未见状态、distribution shift和长期SLA均须由此验证，离线逐状态保护不能代替它。

当前用户授权止于A。这里冻结B/C的依赖和一次预算，**不代表批准执行B/C，也不开放训练、认证开发、V3或8C-5**。

## 8. 最强反例与失败解释

- teacher所有margin增加，仍可能因压低轻微错误动作而提升严重错误概率。必须分别检查E和P。
- 相同公开输入可能隐含不同teacher需求；原alias检查无冲突只排除已有集合的完全别名，不证明Markov充分性。
- 固定见证约束可能比真实行为安全集合更窄；SLSQP失败不证明policy表达能力不足。
- 原Adam半径可能不足以跨越错误logit边界。只能记录该半径下未达纠错，不能缩步、加步或放大半径救活。
- 即使每次风险小幅下降，也可能40位置不跨界；这时仍失败，不把分布改善改称可靠纠错。
- 原moments预测与修正位移不一致，可能反复提议坏向；不在本设计中追加moment修复。
- 固定teacher状态的证书无法保护策略自己的未见轨迹；不能宣称全局安全或闭环收益。
- 如果BC/B6同等改善，只支持结构指导更新接口的共同改进，不证明PPO或RL独立必要性。

## 9. 与三项既定研究贡献的关系

建模继续提供可信的6G-TSN跨域事件与合同实验环境；本设计不新增协议或建模创新。结构引导通过Z/Y-H-O形成的G，直接限制实际policy更新及探索风险，尚需成功的有限行为验证。RL继续使用原B4 PPO，必须与同接口BC/B6比较，才能判断环境回报的额外价值。

**设计完成不能认证三项独立原创创新，也不意味着有效作用已经打通。** 正确的下一证据是原共享参数中的非退化安全进展、固定窗口真实纠错，之后才是闭环SLA及RL独立收益。

G1～G7=true，G8_original=false、G8_claims_closure=true；全部旧No-Go保留，Learning/Amortization/Closed-loop Benefit与RL独立必要性仍false。历史4N绑定例外继续公开。

来源：[全量行为风险复核](../artifacts/mainline_behavior_contract_review_v1_1/RESULTS.md)、[原更新接口](../../rl_training/stage8c4n_learning.py)、[原最终位移方案](MAINLINE_DEBT_ORDER_UPDATE_REPAIR_DESIGN.md)、[已停止可行性结果](../artifacts/mainline_repair_feasibility_v1_1/RESULTS.md)、[原4N规格](../configs/stage8c4n.json)。
