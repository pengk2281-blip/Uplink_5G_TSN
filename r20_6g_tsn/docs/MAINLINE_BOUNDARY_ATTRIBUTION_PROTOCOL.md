# 原训练边界首批完整目标归因：执行前协议

本轮依据用户“排查原训练的真实更新归因”。锚定原6G-TSN、Z/Y-H-O指导及原B4 PPO；不改方法、不调用Learner.update/optimizer.step，不恢复训练权限。

## 可恢复范围

B4/B5/B6×seed42/7/19×checkpoint0/3，共18单元，只恢复原episode1/4的第一minibatch（原更新1/121）。两episode原配置均为dev-normal，由原轮转顺序决定；不根据结果挑选。不得外推joint/stress或全部2160更新。

checkpoint包含确切更新前policy/value、Adam、采样RNG和动作RNG。B4/B6用冻结policy重建原12条自身轨迹（30720决策）；B5直接使用原静态teacher配置数据，没有自身轨迹。所有future TB仅由原development环境读取，student/梯度只用原数值公开输入、动作、已释放回报/成本和合法teacher标签。

重建必须与原对应trajectory的action hash、metrics、debt、exploration、结构计数和FLUSH相同；时间字段不比较。policy/value/optimizer/计数不得改变；仅本地重放所需RNG按原调用消耗。原采样序列须在checkpoint3/6上验证generator bytes与update计数，首批idx/demoids/BC第二batch精确恢复。

动作及终点相同不是直接保存的逐步输入相同。完整输入的身份来自相同冻结代码、配置、磁带、初始checkpoint和确定执行重建；必须披露该依据，不能把新记录称为历史原文件。

## 计算与输出

在确切保存的更新前参数上，按原实现恢复PPO（含entropy）、own CE、static CE及加权完整目标；BC恢复两个static batch，B6不含PPO。保存输入bundle、各梯度、原moment和派生Adam delta。所有求导使用autograd.grad，不向参数.grad累积，不调用优化器。

按原lr/betas/eps、完整梯度和保存moment导出原算子应产生的delta。原更新后逐batch参数没有保存，因此称“重建完整目标下推导的首批Adam方向”，不称实测历史有限步delta。若源输入重建一致，完整梯度具有比E4最终参数处代理更强的恢复依据，但仍不能冒充全部历史更新归因。

只做一次原步长临时functional forward：同一首批目标有限变化，以及全部7680静态teacher状态的greedy动作、point-label/G最优集合一致率、精确regret变化。teacher多最优、单/多合法及三配置分层，零分母N/A；不保存扰动checkpoint。所有18单元全量报告，不选有利方向/seed/步长。

梯度内积与目标变化只诊断该输入上的局部对齐。Adam非线性且有moment，不把分量delta相加叫独立贡献。静态动作/regret不等于闭环SLA或RL必要性，teacher G不等于长期最优。BC/B6同样现象必须保留。

## 预算与复核

每单元300秒、执行总5400秒，独立只读复核5400秒；单次尝试，超时或不一致停止，不换节点、不加seed、不重启训练。若执行入口存在代码错误，仅记录阻断和原尝试，不用已产出的部分结果选择新口径。

独立review从保存的数值bundle、原checkpoint和采样RNG重新计算GAE、masked CE/PPO、梯度、Adam delta和全部静态动作指标；不直接采信执行汇总。工程tol abs1e-10/rel1e-8，方向近零1e-10；沿用原1/20 regret阈值及精确logit tie。

执行前后核验原封存，原4N N2_tests.json绑定例外照实保留。完成只意味着18边界首批恢复审查完成；其余2142更新没有因此恢复，E5-A1仍No-Go，各收益false、G8_original=false、G8_claims_closure=true保持，无V3/8C-5/认证开发访问。
