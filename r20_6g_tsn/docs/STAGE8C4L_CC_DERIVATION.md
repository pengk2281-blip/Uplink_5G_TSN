# Stage 8C-4L：合同几何、投影改善与唯一P1/P2推导

本文件先于新规则结果登记。经典Z/Y、H/O不变。不宣称唯一最优控制或稳定性定理。

## 1. 语义闭合

单流固定正分母时，M/N≤ε与M−εN≤0严格等价。Z的递推给出Z≥M−εN；Z是反射债务，**并非**每时刻都等于累计净超额（负历史信用会被截断）。Z/N→0且N→∞是长期比例约束的充分条件。有限业务停止后仅Z/日历时间→0不能推出最终比例满足。原始Z可表达比例约束；错配是跨流raw debt drift、连续比例超额与阈值满足数的控制几何不同。

当前A/B的ε=.1/.2以及A的η=10^-4均为研究合同/目标，不是标准可靠性门槛。标准业务来源中的20B、2ms周期、2ms survival time保留；1ms deadline、receiver恢复模型和125μs报告是研究实例。长期VQ语义与有限1280ms指标并列，当前合同未公开session总量、终止时间或保证每个prefix满足SLA。

## 2. 五个不同对象

Z：packet-equivalent历史债务；m=ε−M/N：已报告经验比例边界；S=1/(N+1)：新增success/miss两分支比例差；H：即时最后首传/重传路径；O：同一联合四机会rollout下的动作服务向量。N=0时经验比例/margin未知，不伪造为0。

新增e∈{0,1}结果后p_e=(M+e)/(N+1)，p_1−p_0=1/(N+1)。固定曝光下替换一次结果则是1/N，不能混用。边界敏感度1{M/(N+1)≤ε<(M+1)/(N+1)}；continuous excess敏感度=[p_1−ε]+−[p_0−ε]+∈[0,1/(N+1)]。

Class A time：已报告曝光T_obs=watermark，p_U=U/T_obs，margin=η−p_U；新增已知长Δ的区间，增加u ticks的比例敏感度1/(T_obs+Δ)每tick。Y是ticks债务，不能与Z原始相加。

## 3. 可因果实现的共同投影

I_i为当前public DTO内O可处理、无pending反馈的radio packets。q_i=|I_i|（含已ACK未deadline结算者）；D_i=N_i+q_i。这里D不是最终曝光，不包含未来arrival。对当前合同，O窗口覆盖I内deadline；代码拒绝窗口外cohort。O.X必须≤q。

对同一根动作a，公开模型均值投影h_ai=M_i+q_i−O^X_ai−ε_iD_i，E_ai=[h_ai]+/D_i（D=0无该通道）。其比例变化为−ΔO^X/D，正部截断体现margin，除数体现敏感度。**这只是positive part of mean的Jensen下界surrogate**；E[(p−ε)+]不能从只有期望X的冻结O唯一恢复，阈值满足概率更不能。exact counterexample另积分真实分支；不修改O去取得oracle信息。

O时间窗口长度W由当前公开calendar、已知packet deadline和冻结depth按reference的end规则计算。由于报告水位至当前tick的unavailability未知，g=tick−watermark，真实缺口∈[0,g]。共同观测曝光为T*=watermark+g+W=end；时间正部为F_ai(b)=[U_i+b+O^U_ai−η_iT*]+/T*，b∈[0,g]。不猜gap真值；对idle→a改善采用区间最小值，端点足够（两个正部之差关于共同b单调）。仅O.time_mask为真的A启用；masked不是零真实成本。

## 4. 单一目标族导出P1/P2

使用当前固定的dimensionless优化压力z_i=Z_i/(1 packet)、y_i=Y_i/T_i(period)。这是从经典VQ得到的动态约束权重，不是改写Z/Y、不是额外调参乘子。选定一个目标族：冻结当前压力的加权positive constraint excess。没有short/class bonus，没有λ搜索。

P0原公式：ΣZ ΔO^X−Σ_A Y ΔO^U/T_i²；来自ΣZ²/2+Σ(Y/T_i)²/2的一阶packet/time债务漂移，不能声称直接优化JE或JS。

P1：同一正部目标，按自然债务单位计超额：

G1(a)=Σ_i z_i([h_idle,i]+−[h_ai]+) + Σ_A y_i min_b{([k_idle,i(b)]+−[k_ai(b)]+)/T_i}。

其中k_ai(b)=U+b+O^U_ai−ηT*。P1已经引入当前margin及正部截断，但没有比例曝光敏感度。单位基准是1packet和1period；因此不是比例目标。

P2：把同一constraint excess转换为合同比例：

G2(a)=Σ_i z_i(E_idle,i−E_ai) + Σ_A y_i min_b(F_idle,i(b)−F_ai(b))。

这是**debt-weighted projected ratio-excess improvement (CC-VQ)**。向量PCI_a=(E_idle−E_a,F_idle−F_a)先分通道记录，再由VQ动态压力组合；没有将VQ藏进瞬时margin。Z/Y为0时对应压力为0，H仍保护即时机会，EDF打破相同分数。P2同时依赖Debt、margin、sensitivity、H和完整joint O。不等价于普遍最优JE/JS控制；weighted JE与unweighted JE仍可能不同，须红队反例。

## 5. Recoverability与prefix边界

联合集合C_O=conv{(O^X_a,O^U_a):a为H合法动作}；每个顶点对应一个共同后续H-EDF rollout，不是分别求每flow最大容量。可检验是否存在**同一个**顶点/混合同时使所有h≤0、所有时间k≤0。它是当前已知cohort、均值、固定续策略的局部recoverability，既非完整策略容量区域，也非最终session可恢复性。

P2通过每个完整joint action向量的正部改善自动条件化局部偿债能力，不另外插入cap/bonus。高S但多个后续共同方案可恢复可暂缓；高S且仅一个joint方案可恢复会产生较大PCI。不过未知未来到达意味着最终recoverability仍unknown；P2仍可能过度关注prefix且不能保证消除4K长流边界伤害。早期1miss、以后充分成功能最终满足的反例必须保留，不能把prefix研究投影改称合同硬约束。

## 6. 非冗余与信息限制

相同Z可有不同历史净margin；相同margin可有不同N/S；同Z/margin可因共同竞争O不同而动作不同。S由N确定，不是独立于完整报告历史的新信息；Z/margin/S是不同充分统计，不宣称信息论独立。P2权重选择是有目标来源的**待验证控制设计**，不是由业务合同唯一推导的最优策略。

仅输入immutable Observation/O/公开model，不读executor未来、ID前缀、session结束或私有trace。判定实际改进须等本轮三CRN完整回放；若No-Go不增第四规则。
