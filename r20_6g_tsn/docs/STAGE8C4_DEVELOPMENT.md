# Stage 8C-4：结构化VQ-Guided RL有限开发结论

固定题目：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。

**开发No-Go；不进入8C-5，不开启held-out，G8=false。** 本轮完成训练机制实现，不能据此声称异构长期约束控制已学会。G1～G7与冻结保护以本轮`artifacts/stage8c4/review.json`为最终可复核入口。旧3C凭证/初始actor/source/开发认证划分均不回写，本文为独立后继。

## 1. 执行范围与训练合同

六开发trace固定顺序：normal、phase、joint、availability、recovery、stress。A1/A2/A4/A5 × seed42/7 × 6 episode = **48训练episode**；每run **24 minibatch更新**，last checkpoint；没有增加真实训练量、seed或搜索系数。单元测试的40step utility诊断是临时独立actor，未用于真实训练初始化。

A5完全继承冻结physical20→32→16→utility以及分离constraint/opportunity encoder、cross-flow signed guidance、H mask。训练只更新physical utility参数及独立vector critic。A1保留同physical/H，guidance=0。新A2 basicZ控制输入21维，新A4同信息无结构控制输入60维，均保持32/16隐藏层；actor参数分别1217、1249、2497、1217。输入/参数数不完全匹配，不能把A4/A5差单独当作结构贡献认证。旧PPO/oldZ0不改，也没有冒称它们参加了新合同匹配重训。EWMA/cumulative+O按用户允许的可选项留到后续；本轮未训练，不能认证Z相对统计量优势。

### Vector critic与loss

独立27→32→16 encoder，输入公共physical平均特征与逐流Z、Y/T、class、ε、周期、共同O摘要。三head：V^r、逐流V^Z、ClassA-only V^Y。ClassB time mask阻断target/loss/output梯度，缺失合同仍为None。Critic不共享actor参数，无critic梯度污染actor encoder。

三个独立GAE，γ=.9、λ=.95按UL decision折扣，terminal FLUSH bootstrap=0。actor是reward clipped min-surrogate + optimizer_multiplier加权的两个独立cost clipped max-surrogate − entropy；critic是分别记录的三MSE。完整公式见`STAGE8C4_TRAINING_CONTRACT.md`。

业务Z/Y与训练器μ严格分开。μ初始0，episode完全FLUSH后按真实平均超额、time超额投影更新，步长固定.001，供下一episode；六episode间保留μ，独立业务episode仍重置业务状态。G是固定已知模型prior，不加入真实reward或cost target。如此没有重复计同一实际deadline事件，但不声称有限折扣dual等价于已证明长期SLA优化。

### 时钟/信用/尾部

实际UL action→物理delivery/deadline→receiver区间measurement→延迟3840ticks report release→向量cost进入最新已发生transition→完整FLUSH→GAE/PPO更新。Z只在真实deadline结果已释放后计；Y用真实U时间积分除T，不以packet count替代。prelude单列外生label，最后transition收齐report；late delivery保持late，不同时当drop重复惩罚。

所有online actor/critic仅接公共DTO。未来trace只交给G4 executor；实际未来结果用于事后target/反事实结果评估，不输入当前actor、H、O或value。既有报告/泄漏测试继续回归。

## 2. 梯度、utility与数值

24新增训练侧单测通过；独立批次reward/Z/Y readout与actor utility都有梯度；固定G/O/H无梯度。ClassB Y屏蔽、独立critic encoder、checkpoint RNG/参数验证通过。首步actor encoder梯度0是零utility readout的预期，两seed其余23/24更新批次encoder梯度非零。普通discovery加3A/B、3C与本轮研究测试，fresh总计**693项全部通过**。

同G而物理可区分的utility sanity：目标动作概率**.50→.621825**。早期一项夹具将完全相同的physical特征要求utility区分，导致测试失败；修正夹具后通过，失败原记录保留，未改actor。另一次G4日志直接比较JSON list与运行时tuple得到伪差异，规范化后12次物理事件逐项相同；两个诊断修正均未改训练模型或结果。

真实训练无NaN/Inf，H合法性100%，evaluation主动idle=0，两seed没有all-idle collapse。但“不全idle”不等于没有Class starvation：stress存在B流0按期，规则也出现；其中有不可行负载/相位限制，不能据此承诺所有流SLA可修复。

### 尺度

| A5训练多动作窗口 | seed42 | seed7 |
|---|---:|---:|
| 多动作 / 总UL窗口 | 34/180 | 34/180 |
| 平均utility跨度 | .010824 | .015035 |
| 平均G跨度 | .795813 | .570074 |
| G跨度>10×utility跨度窗口 | 17/34 | 16/34 |

utility确实非零且在低G时能改变选择；压力窗口仍多由固定G主导。不能把这解释为RL已经学到规则之外的稳定协调能力。本轮不调G gain或optimizer。

## 3. 两seed结果：预登记六family等权

每个family内部所有生成包都在分母；跨family等权是冻结统计合同。下表是开发描述，不做显著性/排名结论。

| 指标 | seed42 A1 | seed42 A5 | seed7 A1 | seed7 A5 |
|---|---:|---:|---:|---:|
| overall on-time | 64.4147% | 65.4563% | 65.4563% | 64.4147% |
| worst-flow miss（family均值） | 70.8333% | 50.0000% | 54.1667% | 47.9167% |
| positive average SLA excess | 35.0278% | 26.9514% | 22.5417% | 26.8472% |
| positive time-unavailability excess | 6.6429% | 0% | 10.9746% | 4.2941% |
| 满足全部合同的flow比例 | 40.8333% | 25.0000% | 37.5000% | 25.0000% |

seed42总体**+1.041667pp**，seed7 **−1.041667pp**。seed7损失超过原**1pp**界限，不将其四舍五入成通过。合并104包时A5为68/104、67/104；packet-pooled差±.961538pp只是另一口径，不能替换冻结family统计使gate通过。SLA满足比例两seed均下降，平均SLA超额在seed7反向；worst/time改善不能覆盖这些冲突。

### Critic学习证据

| 最后stress批次EV（同批GAE target） | seed42 | seed7 |
|---|---:|---:|
| reward | .031114 | .054155 |
| average Z | −.005153 | −.006685 |
| availability Y | .002550 | .000514 |

reward EV有微弱正向迹象。三MSE末批次都下降，但Z仍EV<0；Y接近零且活跃批次EV改善不一致。无真实U的批次Y target方差极小，EV可低至−21/−22，不以该极端值当业务效果；它揭示当前value误差相对微小time signal过大。所有EV是**in-sample学习诊断**，不代表独立泛化。不能宣称constraint critic可靠。

日志命名核查：冻结update日志中的`TD_residual_before/after`实际是GAE target−value的拟合残差，不能当成一阶TD error。独立事后诊断已按δ=c+.9V_next−V、terminal V_next=0重新逐通道计算真实一阶TD并保存；旧训练代码/日志不回写，此命名限制明确保留。

## 4. Z/Y/O实际行为与约束激活

最后greedy replay，在**同一公共state**分别置Z、Y、ΔO为0进行干预：

| 改变argmax的窗口 | seed42 | seed7 |
|---|---:|---:|
| Z | 12 | 12 |
| Y | 0 | 2 |
| O | 12 | 18 |

probability变化分别21/0/21及18/6/20。Z与O共同收缩，因此计数重叠，不能相加为独立收益。对每channel首5个已改变action执行同一executor trace的事后反事实，共24/32个有重叠诊断；完整增减与constraint结果保存在mechanism诊断，未挑选有利窗口。相对A1窗口已因策略改变而state不同，不能仅按tick差声称Z因果收益。

高债务且所有action的边际ΔX/ΔU为0时，对该flow的guidance贡献严格0；仍保留真实债务，不自动删除不可控miss，也不保证utility永远不选它。五类Z/Y、无偿债机会、共同资源、externality冲突两seed均保持既定方向，H最后机会优先。

Y真实训练U积分为422908/302077ticks；positive Y cost batch为30/22；可见非零Y view为64/210、60/210。按全部844个ClassA released report精确重放，Y增长112/80次、下降147/163次；这些是报告更新次数，不是按decision抽样的view次数。因此**不是Y从未激活**。但信号落在有选择自由度的窗口较少：正constraint label有84/149、58/119结算于单动作窗口，其中77/55结算于空候选窗口。这是冻结release-window信用与训练机会受限的诊断，尚未证明单独因果来源；本轮不回填到早期动作、不改合同。

ClassA/B权衡：A5能减少A的DOWN时长，部分B仍SLA不满足；不称全面公平改善。seed42最终Y本身未产生action改变，也不能将0 DOWN自动归因于学会Y控制。

## 5. 强规则与464状态

| 对自由DP / 同H DP一致 | seed42 | seed7 |
|---|---:|---:|
| A1 | 363/464；375/464 | 424/464；436/464 |
| A4 | 343/464；355/464 | 374/464；386/464 |
| A5 | 446/464；458/464 | 451/464；463/464 |
| 固定Z+H+O规则 | 451/464；463/464 | 同左 |

A5seed42同H平均regret=.000120259，seed7=.000001940；相对未训练reference，42出现5个额外teacher偏差。H仍全部合法、五冲突方向未破坏，但不能称teacher行为完全不变或学习提升。

开发全六trace，相对规则seed42的greedy action完全相同、总按期差0；seed7改变34个action、总按期少1包。**尚未证明RL学到规则不能表达的额外有效协调**。当规则/DP在小窗足够强时，RL可扩展性的研究目标仍需新证据，不凭网络存在宣称成立。

## 6. 运行成本与可重复性

| 六episode A5合计（本机CPU，约） | seed42 | seed7 |
|---|---:|---:|
| collection | .672s | .660s |
| exact O | .120s | .122s |
| actor forward | .127s | .125s |
| gradient update | 2.737s | 2.735s |
| O/collection | 17.86% | 18.45% |
| O/(collection+update) | 3.52% | 3.59% |

另用固定同decision的原G4执行链测量12个物理replay，结果/事件规范化完全一致，G4计时写入诊断。collection余项含observer、critic、report、Python调度，不冒称全是G4时间。JSON/log I/O与整轮teacher诊断不在上述分母。机器计时波动不影响整数事件时间；O仍不具有实时部署保证。本轮没有compressed O重构。

8个last checkpoint包含actor/critic、两个optimizer、actor RNG、batch RNG、μ、step/hash。保存加载后随机动作/概率/物理trace/metric逐字节规范化相同；无第二次真实训练来做重复证明。非CPU数据按manifest封存。

## 7. 判定与下一步

实现可执行、梯度/时钟/FLUSH/H/信息边界/checkpoint通过；**开发资格No-Go**：

1. seed7超过原1pp总体损失门槛；
2. Z critic可靠学习尚未成立，Y学习方向与作用不稳定；
3. 两seedSLA满足比例恶化，独立长期constraint coordination未成立；
4. utility在压力窗常远弱于G，强规则之外的收益尚无证据。

不追加episode/seed，不搜索系数，不改架构或报告时钟，不开启held-out。后续仅允许基于已保存轨迹进一步诊断上述接口/尺度/credit限制；是否做任何修复应另行取得明确证据与授权，不能把No-Go自动转成新的训练。

题目继续保持；建模与无训练机制证据仍有效。方法创新仍是结构化研究候选，不能升级为已认证的性能贡献；适用边界分析可纳入本次训练/负结果。G8=false。
