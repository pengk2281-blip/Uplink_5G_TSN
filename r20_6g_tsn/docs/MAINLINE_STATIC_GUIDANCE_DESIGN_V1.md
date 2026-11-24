# 原静态teacher指导项整改：单一变更设计与有限行为准入

2026-10-08。用户“按建议顺序推进”后完成顺序A的具体设计及顺序B的事前条件准备。当前只批准设计、只读数据接口检查和合成反例检验。**新loss原状态计算、候选参数前向及训练均未批准。** 原停止决定与封存不改。

## 唯一拟变更

拟修改的条款是原B4/B5/B6的**静态teacher指导项函数**：由原加权单标签CE改为原完整G的归一化期望结构regret。该项仍处于训练指导通道，不进入环境reward、critic或student在线输入。

设s是原静态记录，L(s)是原合法动作集合，T是原teacher标签，G是原Σ[Z_i ΔX_i−Y_i ΔU_i/T_i²]，p是原masked softmax。冻结定义：

    d_s = max_{a in L(s)} [G_s(T)-G_s(a)]
    rho_s(a) = [G_s(T)-G_s(a)]/d_s   (d_s>0, a合法)
    rho_s(a) = 0                    (d_s=0, 或a非法)
    R_static = mean_s [w_s sum_{a in L(s)} p_theta(a|s) rho_s(a)]

T须为原合法标量最优动作，使用Fraction检查原分数与最优集合。全部合法动作同分时loss为0，不强迫复制其中一个平局标签。每条记录的rho固定，不依赖训练结果或策略参数；无拟合系数、温度或调参schedule。归一化保持同状态原G-gap比值，不保留不同状态之间绝对gap大小；它不是CE等强度的恒等改写。

原目标仅按以下位置替换：

    B4: L_PPO + lambda/2 * (CE_own + R_static_A)
    B5: 1/2 * (R_static_A + R_static_B)
    B6: 1/2 * (CE_own + R_static_A)

own CE、原weight、128分母、重复采样、源系数及lambda计划保持。mask前后的合法域、包含非法present候选的pooling、54→32→16→1网络、零读出、reward、critic、GAE、PPO/entropy/clip、Adam及step、moment、RNG、配置与seed均保持。部署仍公开物理/合同/Z/Y/H+原mask，无exact O。

这是**一项待批准的loss变更**，不能称为日志调整或在原冻结下已允许的“接口整理”。完整G从已封存静态元数据增加到该指导函数的数值输入；与旧单标签CE相比，监督利用方式更丰富。因此旧新差异不能全部归于优化几何，更不能归于RL回报。

## 为什么只改静态项

完整原7680条静态分数已在既有元数据封存，需按原global record ID核对features/mask/target/weight及动作序列。原teacher_data.pt本身只保留这些数值字段，不能误称其中直接包含完整G。

原自身轨迹annotate代码计算完整G后，仅保留target、weight、region、gap、regret与joint等摘要；bundle没有全动作G向量。故不以摘要猜测其余分数，不新增own teacher O查询，不将own状态用相似特征配到静态G。本提案保留own CE，避免暗中追加训练信息恢复或第二项修改。

原样本审查中实际新恶化数值类入批72个pair均有原静态record ID确切出现。新提案因此明确针对已确认的静态指导传递问题；它不承诺消除未观测历史own CE的全部失配。源绑定只读检查不计算新loss在原策略上的值或梯度。

## 所针对的问题与最强反例

CE主要拟合单个teacher动作概率；新静态项直接使用长期债务、H/O机会形成的相对结构损失。它允许teacher同值集合，不将VQ变成普通feature，不将G加入RL reward。预期是让训练静态项更直接反映结构行为代价；**效果待验证**。

在合法logit坐标，其解析梯度为：

    dR_s/dlogit_a = w_s p_a [rho_s(a)-sum_b p_b rho_s(b)]

这不是原多候选CE梯度的统一正比例变换，因而可能改变已确认的自身坏向。但它只使自己的期望归一化regret下降，不能保证每个关键margin、greedy G-regret、其他状态或有限Adam更新改善。

合成检验必须保留两个失败反例：

1. h=[0,-1,10]、G=[0,-1,-1/10]、零读出。新项可使teacher相对候选1的margin有利，却使teacher相对候选2的margin坏向；期望loss可下降而greedy结构regret从0变正。不能声称换目标就保护了全部关键排序。
2. 两个共享参数状态分别有h=[0,1]与h=[0,-3]，均G=[1,0]。各自自身方向有利，平均后仍可损害第一个状态。不能声称直接G指导自动消除跨状态聚合。

另检查singleton、全合法同值、多最优、非法候选、权重、固定批次分母、极端合法logit、G正仿射变换、bias零方向及解析梯度/独立有限差分。合成行为不是原模型性能，标准损失表达也不认证原创性。

## 顺序B的条件已事前固定，但尚未执行

若明确批准本项loss及**仅一次有限静态候选检查**，对象为原B4/B5/B6×seed42/7/19×cp0/cp3全部18边界，每边界原2996对及7680状态，原实际128次静态采样完整保留。不能用九首步缩小旧18边界标准，不能复开旧最终位移求解或挑可行边界。

每边界只按原theta及静态采样求该项新梯度。原保存的own CE/PPO仍是同参数、同batch分量，按原系数合成；按原clip/Adam超参数与原moment计算唯一候选delta。不调用optimizer.step，不提交参数/moment/RNG/计数，不保存扰动checkpoint，无缩步、solver或备选算法。cp3使用原CE历史moment，属于现有状态兼容性检查，不等同于全程新目标产生的训练历史。

必要条件全部同时成立：

- 原全部protected margin实际下降≤1e-10；不是只检验一阶方向。
- 原全部7680状态逐条**精确原G-regret不增加**；部署按精确最大logit、deadline/packet ID平局，不增加容忍。
- 有原错误的每个边界至少一条原正regret纠正到零，且原错误状态集合的原G-regret总和严格下降。
- 相同batch原完整目标有限值不升，并另外要求新完整目标有限值不升。保留原门槛，不因换目标而豁免旧目标。
- delta范数≥原Adam delta的5%，H/action/last/retry违规为0；零更新不算通过。
- 全18边界、原输入和完整计数独立复核；任何缺失、异常、超时、hash差异或门槛失败均停止。

暂定的未来单次预算为执行720秒、独立复核720秒、每边界40秒、输出256MiB、科学尝试1次、重试0；具体执行实现仍须先核查并绑定。预算不因结果增加。新旧候选分开登记，旧修复停止和失败凭证永久保留。本设计不产生B门通过凭证。

## 顺序C/D不能自动进入

B通过也不自动解除训练锁。有限development训练需另行具体授权，沿用原6episode、2epoch、minibatch128、seed42/7/19、0/3/6节点、train/validation分割及原4N non-inferiority/收益门槛；不重新选择阈值或只看整体OT。原4N negative结果不覆盖。

BC/B6必须采用同一静态项，监督消费与teacher成本完整计入。它们若同等改善，只支持静态结构指导完善。B4与B6还存在原lambda与entropy差别，仅凭二者表现不能严格隔离reward；未来严格RL因果主张需相应证据，不在本设计额外增加对照或预算。

## 当前交付与权限

本文件、独立配置和纯合成数值原型使拟议修改可审查。设计检查与静态输入绑定检查另存独立目录；它们只支持表达式/数据接口可核查，不支持修复成功、原状态行为准入或方法收益。

需要明确批准的下一项只有：**将原静态teacher CE替换为本固定R_static，并允许上述18边界一次临时有限检查；不允许训练。** 此确认来源于用户此前“无新loss”的限制和已封存停止协议，不能由编制本设计自动取代。

G1～G7=true、G8_original=false、G8_claims_closure=true；Learning/Amortization/Closed-loop/RL独立必要性=false；V3/正式8C-5=false。当前loss_change_execution_authorized=false、real_candidate_evaluation_authorized=false、training_permission=false。首步局部诊断不再追加。

来源：原stage8c4n_learning.py及stage8c4n/runtime.py、已封存teacher_data与sorting inputs、mainline_sample_guidance_v1结果/独立复核、旧repair_feasibility_v1_1停止凭证、MAINLINE_AFTER_SAMPLE_GUIDANCE_NEXT_STEP_20261008.md。
