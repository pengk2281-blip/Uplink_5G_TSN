# Stage8首版设计：局部服务预测与可观测违约债务

2026-10-02，G8尚未认证。先登记定义，再实现和训练。保留原方案§7.4、R222的预测性服务主线；本轮用户要求长期约束检验，因此**另行选择此前仅候选的约束债务层**，不将两种队列混称。若用户另选路线，须显式修订合同，不能按结果选方法。

## 数学合同与信息权限

所有物理时间仍为integer ticks。仅使用已生成本地packet的静态信息、已发生的服务记录、已返回ACK/NACK与公开日历/转送/CQF参数。不能读取真实CQF队列、packet.delivered、未返回的decode结果或未来trace。

### 1. 报文级影子服务队列R

ACK在u返回，成功解码时刻由公开时延重构为`u-feedback_ticks`；推演入队release为`e=u-feedback_ticks+forwarding_ticks`。CQF首次可服务边界为`b=phase+(floor((e-phase)/cycle)+1)*cycle`，完成候选为`b+cycle`。对截至当前t已经报告的成功packet，按(e,packet_id)排列，在预测的每批buffer=1/gate=1上作局部服务重放；同批次超额登记预测capacity rejection。迟到ACK可以重构过去，但**当时的在线状态不回写**。

`R(t)`为已确认的局部推演作业中尚未到预测完成时刻、且未被预测丢弃的数量；可写成集合递推`P_next=(P ∪ A_known) \ S_predicted \ D_predicted`，R=|P|。它是预测性队列，不等于真实下游buffer。初始化空、每个UL观察时更新，reset清空。成功的服务项是预测CQF完成，而非oracle completion。

对每个当前合法候选，另计算公开模型的latest-entry slack和“假设本次失败后是否仍有合法期限内重传”的布尔值。latest入口为`最后一个b<=deadline-cycle的门边界−1 tick`。这些是原31维输入与静态模型的**可推导特征**，不能冒称独立新信息；作用是否仅为特征预处理必须用额外控制判断。

### 2. 每流可观测代理违约债务Z_f

在packet的deadline d已到达后，按照**在d前已返回**的报告判定代理结果：局部服务推演预测完成<=d且未预测overflow则成功，否则代理违约。没有报告的packet单列unconfirmed。必须在同一deadline对同流packet批量结算，避免逐packet截断顺序依赖。

`Z_f^+ = max(0, Z_f^- + w * (M_f - s * epsilon * N_f))`。

- N_f：本次到期的已生成本地packet数，包括未调度与双失败；不按空UL步扣预算。
- M_f：同批代理未按期packet数，单位packet，不是未来最终交付标签。
- w=1为update weight，s=1为service coefficient，epsilon=.1为**研究目标而非标准可靠性指标**；Z_f初值0。
- debt服务预算为s*epsilon*N_f，成功到期packet可使债务下降；始终非负，末尾drain后处理所有已到期本地packet。真实late delivery不回补先前违约。
- 本层目标是每流**代理**平均违约率<=s*epsilon。仅在模型/信息足以验证代理等于真实结果的范围才可解读为端到端目标；未知背景或时延失配时不能保证。
- 原G1不允许新增真实下游回执，本轮不修改该权限。这里不把PPO的真实奖励转为在线oracle状态。

队列来自历史的代理结算，因此相同当前packet集合、不同过往违约可产生不同Z；它并非当前真实queue length/deadline/age的改名。反例同时检查：相同本地历史、不同隐藏CQF背景必须得到相同预测/VQ，却可能有不同真实交付，故局部状态不能保证辨识所有损失。

直接从递推有`sum(M-s*epsilon*N) <= (Z_T-Z_0)/w`。只有N趋于无穷且Z_T/N趋零时才得到代理长期平均约束；有限episode、每次reset、bounded observation并不能证明该前提。w/s变化分别改变尺度/目标，不应混作更强理论保证。此为通用债务队列性质，不是本研究新定理。外部原始文献检索本轮连接失败，数学记录以既有方案候选式及直接推导为依据，不伪造新来源。

## PPO接入

A：原31维、原reward、原PPO代码。B：追加14维（R/K、最大债务Z/(1+Z)，四候选各自flow debt、latest slack、retry-feasible），共45维；action5/mask不变。C：B相同state，再使用`r'=r_base-beta*sum(Z_before*w*(M-s*epsilon*N))`，beta=1，事件产生后才结算；它是固定债务反馈参考，非已证Lyapunov最优控制。

网络主体仍分别两层128/ReLU/LayerNorm，优化/GAE/discount/clip不改。输入扩展不可避免使两网络各多14×128个输入权重；因此增加A_pad（45维但14项为零）排除输入维度/初始化预算混杂。B/C/A_pad在同seed的初始参数完全相同。

在独立calibration trace评估预测正确率，冻结后可作C_calibrated参考。若可靠性是一个常数，它仅等价缩小beta，不能宣称可靠性自适应创新。保持原83场景，不按结果改变训练/评估选择。无法稳定证明增量时，G8保持false，报告技术完成与研究贡献分开。

## FDRS对照

FDRS矩阵为link×未来CQF槽的局部时空占用/预留推演，控制gateway offset；R为本无线调度记录驱动的报文级release/latest/deadline预测，存在功能重叠；真实queue是实际积压；Z是按到期packet预算累计的历史代理违约债务。R或Z加RL本身不是首创。FDRS继续保持paper-level、A/B和R1限制。不得沿用旧R223的`R/B=1-sigma`：反例a=10,x=10,C=10给B=10,R=0,sigma=.5，等式不成立。

## 相位与可控性

UL动作只选择当前packet，不改变packet产生相位、UL日历或CQF相位。VQ可以调整竞争顺序/是否idle，不能创造不存在的565/30720期限内重传机会。必须把物理不可达、策略错失机会和未知下游损失分开；不能以较高压力变量声称修复零余量物理边界。
