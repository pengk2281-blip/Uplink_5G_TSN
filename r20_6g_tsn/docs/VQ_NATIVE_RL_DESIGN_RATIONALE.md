# Stage 8B：VQ-native RL设计依据（先于算法实现）

2026-10-04。正式G1～G7=true、G8=false。依据上一轮 `stage8_vq_interface/review.json`、诊断60回放/120训练episode日志，以及Z2两seed开发No-Go。本轮是用户明确授权的一次**新策略结构**探索；历史“最后一次/停止”凭证保留，不能改写为旧方案继续优化。

## 1. 哪些失败原因已经有证据

旧方案有独立成本通道、动作先验和数值/credit尝试，不能称“只把Z拼到state”或“只有一个reward”。60核心回放：36.55%批次Z变化，30705窗口中8008个普通多候选具有不同债务，失期平均首次可调度后3.06步结算。Z2的历史清零干预在seed42改变307个动作、seed7仅1个；其成本残差SD只下降0.55%/1.13%。这证明响应不稳定，**不证明PPO的表达能力不足**。

平坦MLP本可近似结构化策略；已有成本目标也可以理论上表达长期权衡。仍未知：有限数据、目标尺度、成本critic缺失、优化器随机性、物理竞争和网络归纳偏置分别贡献多少。不能从No-Go直接断言architecture mismatch是唯一原因。

## 2. 可直接核对的结构缺口

| 层 | 旧实现事实 | 本轮检验的结构假设 |
|---|---|---|
| state | 按候选位置拼接历史槽；无流级单调响应约束 | 在固定瞬时状态下，欠债增加应提高可偿还flow的policy服务概率 |
| objective | 独立constraint cost已经存在 | 不能仅加另一个reward；检验reward与constraint是否需要分配到不同策略分支 |
| credit | 完整未折扣逐流return，过去episode常数baseline；Z2控制变量未稳定减噪 | 引入学习的逐流cost baseline是明确差异，但无法预先保证方差降低 |
| actor | reward/cost梯度同时改变同一组平坦actor参数；可忽略或反向使用Z | 将即时价值与有正向债务响应的约束head分离，防止一条梯度覆盖另一条 |
| clock | UL动作每机会；Z仅在已到期批次更新；参数episode后统一更新 | 明确部署期event-clock与学习期head-update，不再把cycle/iteration混用 |

最强反例：即使新结构确保债务单调响应，高债务可能来自不可达SLA，强制正向偏置也可能伤害总体性能。因此结构性质不能充当性能认证；必须设置开发No-Go。

## 3. 两种时间尺度及其边界

Fast：每个合法整数UL机会，处理当前packet、反馈/准备、CQF公开相位和H保护。Slow：每流到期批次g→Z，跨包、UL/CQF保留债务。在当前2～8ms周期研究业务下，批次通常比UL机会稀疏；同tick多个到期批次仍可发生，**不是永远严格慢于UL的定理**。

这属于**控制状态/事件时间尺度分离**，不能冒称经典双时间尺度随机逼近收敛。学习期将即时head按原4轮PPO更新，约束head按每完整episode1轮已结算cost更新，作为预声明工程约束，不能由4:1直接推导收敛。[双时间尺度actor-critic研究](https://proceedings.neurips.cc/paper_files/paper/2020/hash/cc9b3c69b56df284846bf2432f1cba90-Abstract.html)的假设不自动适用于本模型。

## 4. 新方法必须解决、也不能承诺的事

必须：保持H硬保护；保留原Z和全部SLA分母；使Z通过结构而非任意concat进入action score；当前不能偿债时bias为0；当前可偿债时存在可检验的流级单调policy响应；独立记录fast/slow梯度和cost baseline；不读取未来；至多一新结构。

不能：证明所有合法当前动作联合可行、宣称p^H是精确联合可靠性、删除无线失败债务、保证有限episode债务稳定、靠命名证明文献原创或性能优势。新的双head也可能失败，失败后不再设计第三套结构。

## 5. 为什么结构化值得有限测试，而不是预设胜利

结构化控制已有先行研究，例如作者公开的[Structure-aware RL for node-overload protection](https://cim.mcgill.ca/~adityam/projects/communication/conference/2021-icc.pdf)利用其模型中已证明的政策形状。本课题**未证明最优TSN调度对Z单调**；只把希望检验的SLA控制响应作为设计约束，不继承其最优性。

共享候选encoder/池化参考[Deep Sets](https://papers.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html)，有助于减少候选位置依赖；不是本课题原创网络理论。新贡献如果成立，只能定位为H/Z约束下的应用机制及经认证的收益。

## 6. 控制可达与违约因果

当前H=0或不存在候选，只说明从**当前状态**没有服务补救，不证明此前调度未造成这个状态。经历一次无线失败也不必然不可控：早些发送可能保留重传。因此不按事后“失败/不可达”删除M。

本轮保持全部 `g=M-epsilon*N` 与原Z；仅policy guidance使用当前名义repayability。精确controllable miss需要合法反事实动作/完整因果比较，不能从实际失败记录唯一推断，更不能让actor读未发生TB。

## 7. 决策

只选择Candidate B（fast/slow dual-head actor）做一套结构原型。仍可复用PPO作为数值更新工具，但不是新优化器家族；“native”仅表示债务控制嵌入策略架构/分支更新。先通过无训练反事实，再只训练NEW的2seed×6episode，旧L1/Z0使用已有同预算checkpoint，**不续训旧PPO**。开发不通过就不进入held-out，不以新结构名称掩盖失败。
