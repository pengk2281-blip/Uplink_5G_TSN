# E4：原训练目标可恢复性及冻结Adam方向审查

执行前预注册。仅B4/B5/B6 × 原seed42/7/19 × 最终checkpoint6，原E2全部74根状态（72错误、2正确控制）。只读诊断，无policy更新、环境轨迹、模拟重放或held-out数值访问。继承E3全部绑定，新增本配置/源码/协议、原训练汇总、全部相关trajectory汇总和本机Adam实现hash。原No-Go与G8=false不变。

## 先固定恢复边界

原源码的policy目标：B4为PPO（含entropy）+λ/2×(自身轨迹teacher CE+静态teacher CE)；B5为两个独立静态teacher minibatch的CE均值；B6为1/2×(自身轨迹teacher CE+静态teacher CE)，不使用环境回报。value网络独立，不直接作为共享policy参数的梯度项。λ按原schedule的最后episode索引计算，不手填近似值。

trajectory JSON保存终点、计数、hash与状态分布等汇总，未保存逐步features、target、oldlogp、reward/vector costs或advantages。checkpoint只在0/3/6保存。因此不重训或重放policy更新就无法完整恢复末批PPO、自身轨迹CE或逐次历史梯度。losses_mean是episode内浮点汇总，不能反推梯度。

可恢复部分：原静态teacher样本；原teacher sampler的randperm/randint序列；保存的policy/Adam moments；原公式和超参数。用seed+840400的CPU generator重放采样操作，n来自B5原teacher配置或B4/B6原trajectory decisions。校验episode3/6的generator bytes与checkpoint相同。恢复末批demoids、B5第二组demoids和自身样本index；自身样本index不意味着其features已恢复。

## 四个冻结方向

均投影到最终checkpoint处固定margin m=z_T-z_实际动作的梯度，不更新参数。float64，正/负/近零阈值1e-12；恒等式绝对容忍1e-10，不由结果改变。

1. E3原负总体静态CE方向，直接引用封存梯度并重算margin投影以核对。
2. 最后实际采样的可恢复静态监督项，在最终参数处重新求梯度。B5是原末批完整监督目标在最终参数处的评估；B4/B6只是静态分量。它不是实际末次更新前参数处的历史梯度。
3. 保存的post-step moments给出末次Adam代数向量u_t=−lr/(1−β1^t)×m_t/(sqrt(v_t)/sqrt(1−β2^t)+eps)。u_t·∇m(final)只是末次算子向量在最终状态处的一阶投影；没有恢复前参数或测量原有限步margin变化，参数加法舍入不作为精确历史位移恢复证据。该向量混合历史项，不能拆成PPO/CE因果贡献。
4. 假设下一批只有原比例静态全体CE：B4 λ_final/2×g_D、B5 g_D、B6 g_D/2。采用原norm clipping max=0.5及epsilon=1e-6，再用保存moments计算t+1向量；仅在克隆张量上作代数运算。这个假设明确移除了不可恢复项，只用于审查静态梯度符号能否代替Adam判断，不是原完整训练下一步或干预实验。

CPU Adam的weight_decay=0、amsgrad/maximize/capturable/differentiable/fused=false；foreach由本机CPU默认解析。逐组核验形状、parameter顺序、step及lr/betas/eps。moment保持不变。合成2维tensor上的Adam step只用于验证代数公式，单独计数，不训练任何研究policy。

## 必须通过的核查与反例

设计检查包括：带非零moment的合成Adam算子复原；合成下一步公式与原Adam实现一致；moment可使同一梯度的方向翻转；clip缩放公式；零margin/零范数处理。复核所有9模型和666个状态投影、采样RNG、原training policy hash/step及memory不变。

既定解释边界：出现Adam有利而CE不利，不能认定历史错误已被纠正；末次有利只代表局部投影。假设下一步静态Adam不利也不能证明PPO是原因。B6始终作为无RL回报反例。诊断完成后应收敛到明确的实验干预假设与信息缺口，不能以此自动追加架构、loss、reward、seed或训练预算。
