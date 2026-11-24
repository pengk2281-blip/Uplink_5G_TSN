# 原更新关键债务排序方向审查 v1

2026-10-08，用户授权“查清原更新在哪一层反转了关键债务排序，再据此选择一项修复”。这是对原更新边界的事后诊断；配置、实现、预算在本次新指标执行前绑定。不是新训练，不以结果调整门槛。

对象为原B4/B5/B6、seed42/7/19、checkpoint0/3共18个边界（原更新1/121，均来自原normal episode的首minibatch）。全部原E5 2996个protected pair及2996个occurrences纳入，G gap严格沿用1/20；不能只选已恶化407条。初始化同seed三方法参数必须逐字节相同才共用J，共12个不同参数位置。

唯一新增量是在匹配的原theta上，调用原Policy求teacher−competitor margin的参数Jacobian J。每位置60秒，执行720秒，独立复核另720秒，输出≤1GiB，一次执行，失败停止。35952次固定参数原policy前向和35952次autograd.grad，绝不调用optimizer.step、Learner.update，绝不保存扰动checkpoint。有限margin仅从先前已封存的前后logits读取。

逐pair比较 J·(-g_PPO)、J·(-g_own)、J·(-g_staticA/B)、原精确权重的guide及total、J·delta，以及有限margin差值。B4系数为PPO+λ/2(own+staticA)，B5为(staticA+staticB)/2，B6为(own+staticA)/2，不用日志λ重加权B5/B6。记录各参数块及隐藏层/输出层作用。梯度求和在线性层面成立；不把各组件分别运行Adam的结果相加。

固定实际预测二阶分母d及偏置修正k，delta_history=−kβ1 m_before/d，delta_current=−k(1−β1)g_clipped/d；独立重算Adam一二阶moment、偏置修正及delta并核对来源。原clip是否生效按原cell记录，不改clip。初始化历史量须为0，隐藏层margin作用须为0，有限margin差与Jdelta须符合仿射恒等式。中期余项单列，不宣称为已识别的完整训练失败因果。

原G使用Fraction；原合法mask、精确argmax以及deadline/packet ID平局规则不改。abs1e−10/rel1e−8仅用于工程等价检查，方向绝对值≤1e−10标为数值未决，同时保留原始数值及精确符号；这不修改E5-A1或任何旧成功判据。所有pair保留、按配置与原critical/region分层，报告原梯度坏向、Adam新反转、原梯度坏向获修复、有限余项新反转及零J。被旧有限步实际选中的动作对另列，但不改变全量分母。

独立复核不调用原Policy或autograd，不直接采信执行汇总：按原两层Tanh链式法则用NumPy重算全部J，单独实现系数、Adam、精确动作/G与分层计数。输入恢复和文件读取可共享，指标计算不可共享。比对全部矩阵、逐pair数值与汇总；全量输入、原参数、RNG、文件哈希须不变。

只读哈希检查可以覆盖封存认证文件的字节，认证语义读取为0。历史4N N2_tests.json绑定例外公开沿用，不能修复旧封存。修复选择发生在复核后：仅选一项具体传递机制的设计，不执行与冻结loss/权重/优化器冲突的改变。不重开E5投影、小步长、初始化或优化器搜索；同样出现在BC/B6的问题不能称RL独有。设计必须同时考虑保护正确排序、纠正已有错误和信息别名导致的不可行性，不能通过拒绝所有更新冒充修复。

G8_original=false、G8_claims_closure=true，既有收益false及所有No-Go保持；无V3、正式8C-5和训练许可。
