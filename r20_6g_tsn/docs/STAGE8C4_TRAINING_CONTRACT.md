# Stage8C-4：向量学习合同（训练前登记）

本轮只用3C六个开发trace；42、7各6 episode，A1/A2/A4/A5各执行同一预算（共48训练episode）。最后checkpoint，不挑best；认证文件不语义读取、不回放。历史83仅回归，不能用于选择。

## 1. 状态与三个结果通道

冻结3C的actor、H、O、observer/report/FLUSH不修改。reward为实际新增按期delivery；平均cost为已释放`M−εN`；time cost为已释放`(U−ηΔ)/T_i`。ClassB的time合同缺失，用mask，不把缺失解释为真实零约束。prelude结果全量单列，是首次动作之前的外生常量；不给不存在的动作credit。所有其他label按冻结release-window只进一次已发生transition；末transition延长到完整FLUSH。

Critic仅见与actor相同的公共因果视图。独立27→32→16 encoder，pooled physical20及逐流Z、Y/T、class、ε、T、共同机会摘要。reward单head；average/time逐流head。与actor不共享参数，阻断critic encoder反向污染actor。三个readout起点0；time head只对A计算loss。

UL decision是折扣步；γ=.9、GAEλ=.95。分别形成A^r、A^Z_i、A^Y_i与三个target；true terminal bootstrap=0。没有把CQF周期当RL step，也不将这些折扣cost声称为未折扣长期SLA保证。

## 2. 固定先验与学到的value

固定G=ΣZΔX−Σ_A(Y/T)(ΔU/T)是已知有限模型的动作先验，保留3C signed cross-flow收缩。它不作为额外reward、不当teacher Q、不进入critic target。utility学到实际随机轨迹的remaining reward/constraint trade-off；critic估计实际多步结果。先验与结果优化涉及相同业务目标，但不是把同一个实际事件重复结算。

在一批数据上令r_t(θ)=πθ(a_t)/πold(a_t)，r̄为PPO clip：

L_actor = −mean min(r A^r,r̄ A^r)
 + mean_i μ_i^Z mean max(r A_i^Z,r̄ A_i^Z)
 + mean_{i∈A} μ_i^Y mean max(r A_i^Y,r̄ A_i^Y)
 − .01 mean entropy。

三个advantage分别中心化，但共用reward标准差单位；常量reward取scale=1，不把稀疏time noise单独放大到单位方差。三个value loss保持分别记录，合计仅供一次反向更新，系数.5。Adam lr=.001 eps=1e−8；clip=.1，grad norm=.5；每episode4 epochs、batch32。原训练合同数值全部继承，不做搜索。

业务virtual_debt是raw Fraction Z/Y；**optimizer_multiplier** μ是训练器拉格朗日数值变量，起点0。只在episode全部结果后投影更新，供下一episode使用：μ_Z←[μ_Z+.001 Σg_avg/N]^+；μ_Y←[μ_Y+.001 Σg_time/accounting_ticks]^+。Y本身仍是ticks，policy的Y/T及time target只是单位调理。μ跨六次更新保留，独立业务episode的receiver/VQ照旧reset。此有限、折扣近似不是已证明的双时间尺度收敛算法。初始μ=0避免在完全未学习critic时引入大的成本压力；六episode不足以证明长期dual适应。

## 3. 对照与限制

A1使用相同physical utility+H，无G。A2为显式basicZ unstructured控制。A4把同一异构VQ/O输入unstructured控制，A5保持冻结structured architecture。隐藏层32/16和optimizer/seed/trace一致；由于输入维数不同，参数数不完全匹配，必须披露，不能单凭A4/A5性能差就认证结构优势。新控制不冒称旧PPO/old-Z0 checkpoint，旧checkpoint不改。

critic在训练后的同批固定target上计算EV/MSE，属于学习诊断，不是独立泛化证据。EV≤0是风险；零真实U时不能声称availability control学会。开发Go必须遵守旧1pp安全上限及新训练机制要求；不以均值好看覆盖critic、Y稀疏或行为缺失。

## 4. 预算与结果封存

梯度与40step utility单元测试使用独立临时诊断actor，丢弃，不占用真实trace，不作为训练初始化。真实训练每method/seed恰好六冻结trace各一次；不得失败后追加episode。日志保留obs/rawVQ/O/G/u/score/action/release-cost/reward及参数hash。训练代码/config和合同在训练开始前SHA登记。保存完整optimizer、actor RNG、minibatch RNG、critic、μ与step；加载逐tensor/逐action/event/metric复核，不重复训练来刷结果。

本轮G8=false。8C-4即使Go也不进入held-out；No-Go只输出诊断，不修改冻结架构或扩大训练。
