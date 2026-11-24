# 原静态结构指导整改：一次有限行为检查协议

2026-10-08。用户在封存设计解释之后明确回复“批准”。此授权只允许替换静态teacher指导项，并完成一次18边界的临时检查；训练不获授权。旧设计中未授权的标志保留为历史记录，新授权另立凭证。

## 研究问题与唯一修改

本轮检验：直接使用原VQ/H/O形成的完整G结构代价，是否能修正原策略的实际动作，同时保护关键债务排序。原加权静态单标签CE被替换为固定归一化期望regret：

    d(s) = max_legal [G(T)-G(a)]
    rho(a) = [G(T)-G(a)]/d(s)（合法且d>0）；其他情况为0
    R_static = mean [w sum_legal pi(a) rho(a)]

原G在既有完整分数中以有理数核对与归一化，之后转为float64。归一化保留同状态的相对差距，丢失不同状态的绝对差距；不视为CE的等强度改写。所有原采样、重复、128分母、weight、系数和lambda保持。

    B4-R_static = PPO + lambda/2 (own CE + R_static_A)
    B5-R_static = 1/2 (R_static_A + R_static_B)
    B6-R_static = 1/2 (own CE + R_static_A)

B5-R_static属于成本敏感监督蒸馏，不冒充原BC。原B5及全部负结果继续保留。own CE不改，因为原自身轨迹没有封存全动作G，不补查O、不用相似状态猜测分数。监督信息利用更丰富，因此变化不能全归于优化几何或RL回报。

## 固定对象和执行预算

原B4/B5/B6×seed42/7/19×checkpoint0/3，共18边界。每边界全部7680条teacher记录和2996个原protected pair。原模型2305参数、present候选pooling（包含非法present候选）、H mask、零读出初始化、PPO、critic、reward、Adam及历史moment均沿用。

每边界只求新静态项梯度，合并同参数、同batch的原own/PPO缓存梯度，按原clip和Adam计算唯一临时位移。使用独立scratch参数前向检查，不调用optimizer.step、不提交训练参数、不保存扰动checkpoint或候选moment。cp3沿用原CE历史moment，仅说明兼容性，不代表从头采用新目标的训练历史。

执行720秒，独立复核720秒，每边界40秒，输出256MiB；attempts=1/retries=0。18边界顺序为B4/B5/B6、42/7/19、0/3。预算包含执行入口后的输入转换及完整性检查。复核单独计时；超时或技术/数据异常立即停止，不重试。科学门槛失败时仍登记所有已预注册18项诊断，完成固定覆盖后停止推进，不能挑选成功边界。

执行预期：18边界、138240状态出现、53928 pair出现；108个网络批次前向、285696状态前向出现、24次新静态autograd、3072静态样本消费、1536原own CE缓存样本消费。这些是静态计算，不能记为环境步或训练更新。合成预检单独计数，不纳入这些原数据计数。

## 必须同时成立的行为门槛

全部2996关键margin每边界下降不超过1e-10。全部7680状态按精确最大logit、deadline、packet ID部署规则选动作；逐条精确原G-regret不增加。有原错误的边界至少纠正一条到零regret，原错误集总regret严格下降。原完整CE/PPO目标和新完整目标在相同batch上均不升。非零位移范数至少为原Adam位移的5%。mask、H及原last/retry保护违规为零。每项、每边界均须成立。

regret用原G的有理数精确计算，不用rho替代。原无错误边界的纠错条款记为逻辑不适用，不捏造纠错。分母为零记N/A。old Adam重建动作仅为诊断参照，不能当作历史训练中实存的下一checkpoint。

数值实现比较允许abs=1e-10/rel=1e-8；这只是独立计算一致性标准，不放宽损失不升、精确argmax或regret门槛。若精确动作/门槛判定因浮点差异不一致，登记阻断，不强行认定通过。

## 独立复核与封存

执行采用Torch scratch前向及静态autograd。复核独立使用NumPy前向、显式链式求导、标量Adam公式、原G有理数和单独动作/汇总/门槛实现；不能直接采信执行汇总。分别核对新静态梯度、原静态CE/own CE/PPO梯度、原Adam参照、候选位移、138240逐状态及53928逐pair、全配置汇总及完整计数。

实施前先完成合成梯度、有限差分、clip/Adam、精确平局、单候选/全同值和零更新拒绝测试，再冻结全部新实现/config/protocol；此后不得修改或重试。旧全部源文件、model/value/optimizer/RNG/checkpoint、凭证和外部运行依赖继承哈希绑定。历史4N N2_tests.json已知不一致继续公开，不修补、不作为关键主张唯一依据。认证数据无语义读取，仅继承已有哈希绑定。

新证据目录保存静态梯度、位移向量及行为logits，均为计算见证，不是可部署checkpoint；不保存候选theta或optimizer state。完成后由独立复核和只读验证入口核查封存。

## 解释与停止边界

G是固定短期公开机会、冻结续策略下的结构目标，非长期全局最优价值。本轮无闭环实验，不证明SLA收益、学习收益、摊销收益、RL独有作用或原创性。监督B5-R/B6-R若同样变化，不能归为RL专属机制。

任何行为门槛失败，则本候选No-Go：不追加loss变体、归一化、weight、lambda、步长、solver、seed、场景或训练。即使全部通过，训练仍需另行具体授权。G1～G7=true、G8_original=false、G8_claims_closure=true；Learning/Amortization/Closed-loop Benefit及RL independent necessity=false；V3/正式8C-5=false。旧停止、封存与验收结论保留。
