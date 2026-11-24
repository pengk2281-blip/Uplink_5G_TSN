# Stage 8C-3C：机会条件化异构VQ引导RL设计

2026-10-04。**设计合同草案，不是已训练算法**。固定题目《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》，研究顺序：mixed contracts → heterogeneous VQs → joint opportunity → structured guidance → RL。G8=false；旧VQ-augmented PPO、Stage8B No-Go、旧checkpoint/83套件全部保留。

## 1. 分层职责

| 层 | 状态/机制 | 职责 |
|---|---|---|
| 即时物理 | 当前已生成packet、准备状态、H_now/H_skip、retry reserve、CQF公开phase | 当前合法性与最后机会保护 |
| 长期约束 | Class A:(Z_avg,Y_time)，Class B:Z_avg；receiver-report watermark | 平均deadline与时间availability欠账 |
| 共同机会 | O^X/O^U，来自共同资源上的因果参考续策略 | 当前动作对全部flow的服务/恢复外部性 |
| 学习决策 | 有参数的instant utility与结构化guidance融合 | 多个合法候选中的动态分配、可扩展近似控制 |

H不刻画历史债务，VQ不决定哪个packet当前可达，O不冒充VQ。time Y按照125µs固定报告区间更新，UL决策约每半毫秒；“长期”指约束记忆与目标时间范围，**不意味着Y更新频率一定比决策慢**。

## 2. 由约束语义推导guidance

设时间债务归一化尺度T_ref取业务transfer interval，保持raw Y单位ticks：

\[
L(Q)=\tfrac12\sum_i Z_i^2+\tfrac12\sum_{i\in A}(Y_i/T_i)^2 .
\]

利用([q+x]^+)²≤q²+2qx+x²，有限窗口漂移满足：

\[
\mathbb E\Delta L\le B+\sum_i Z_i\mathbb E(M_i-\epsilon_iN_i)
 +\sum_{i\in A}\frac{Y_i}{T_i^2}\mathbb E(U_i-\eta_i\Delta t).
\]

对同一已知包集合/窗口，N、Δt与动作无关，M=N−X；故可取**first-order drift guidance**：

\[
G_a=\sum_i Z_i\big(O^X_{ai}-O^X_{ref,i}\big)
 -\sum_{i\in A}\frac{Y_i}{T_i^2}\big(O^U_{ai}-O^U_{ref,i}\big).
\]

ref为相同窗口固定参考动作/策略，各a共用。第一个量无量纲packet count，第二个Y×U/T²也无量纲。它是漂移上界中的线性项，不是精确反射后queue漂移，更不是已证明的稳定策略。若未来clip/normalization，须分离raw Q数学递推与数值policy pressure，不能保留原理论保证措辞。

重要结构是**跨flow聚合**。当前选择packet属于flow i，也会改变其他flow j的机会，G_a不能只用Z_i O_ai。严格C1中从A改B的服务差(−.0171,0,+.171)正体现这种外部性。无可服务机会的flow仍保留真实债务，其所有action边际服务为0时不会无意义抢资源；不能删除不可控miss来制造小债务。

## 3. 结构化actor草案

```mermaid
flowchart LR
  S[当前physical与H] --> E[共享逐流/逐packet编码器]
  Q[已报告Z与Y及class mask] --> C[分通道constraint encoder]
  O[共同机会矩阵与不确定性标记] --> J[opportunity encoder]
  C --> G[跨flow债务×机会外部性融合]
  J --> G
  E --> U[即时utility head]
  U --> P[合法候选action score]
  G --> P
  H[冻结H/资源mask] --> P
```

第一版具体设计：

1. physical encoder仅接受当前因果packet/class/H等状态，输出u_θ(a)；它不接raw历史债务。
2. constraint encoder两独立通道，初始采用明确的(Z,Y/T_ref)量纲；Class B以missing-contract mask屏蔽Y，不用伪0目标混淆类别。单调可学习映射只作为后续实现选项，目前不选函数/搜索系数。
3. opportunity encoder保留O^X、O^U/T_ref的动作×flow坐标及参考差；不把O直接当teacher optimal Q。已实现平均服务O用固定H+EDF续策略；time channel一般pending-report belief仍需实现。
4. guidance fusion显式进行跨flow约束向量与机会矩阵收缩；第一版采用上式G_a，不让MLP任意重写债务顺序/服务意义。
5. actor score_a=u_θ(a)+G_a；固定物理mask后softmax。单位由漂移尺度给出，本轮不试alpha。RL学习u_θ及可扩展共享表示，后续冻结完整数值尺度/网络配置才可训练。
6. 多候选共用encoder与aggregation，packet/flow ID permutation equivariant，不依固定4slot observation限制。idle仍有自己的物理utility和共同机会行；H-critical时沿用冻结保护，无关键保护时保留合法idle选项。

这不是[s,H,Z,Y,O]concat→MLP：Z/Y只能通过显式constraint-guidance通道作用，O含跨flow动作外部性，physical utility与debt channel分离。即使RL更新采用PPO，策略结构也与旧PPO-VQ不同；不能仅凭结构不同声称性能原创。

## 4. 三个必须能解释的问题

- 相同即时/H/O，不同Z：通过ΣZ_j ΔO^X_aj改变相对logit；单机会两flow债务(2,1)/(1,2)产生A/B反向偏好。
- 相同债务、同独立H，不同共同机会：严格例均H2/2；全相同deadline时选A，B/C被CQF截断时选B。该变化来自O而不是未来真实失败。
- Z与Y冲突：以分别有量纲的drift项比较预期miss减少与DOWN duration减少，不直接Z+Y。Conflict A/C有限teacher验证了不同合法动作；若Y=0，长期债务项不自动阻止首次中断，receiver timer需由physical/risk utility学习使用。

这些是代数/有限控制结构验证，尚未证明训练后网络一定保持这些响应。实施准入需再做零训练梯度、同状态债务响应和action-mask检查。

## 5. 观察、belief与信息权限

输入只能是已有Context、公开模型/合同、当前已生成包与已收到receiver reports。实际未来arrival/TB/CQF状态不进入actor、critic或mask。模型分布的hypothetical branches可以用；真实未发生分支不能用。训练/evaluator的true outcomes与在线observation严格分仓。

报告水位之后若有unknown packet result/restoration：保留pending status和事件时间界限；后续实现从已报告状态和历史已到达radio反馈建立belief，或使用明确保守区间。**不能把receiver当前真实DOWN或Y自动提升为可见值**。本轮ExactWindow只接受下一决策前反馈已返回/无CQF碰撞的窗口，unsupported窗口报错，尚非通用belief controller。

所有Z、EWMA、cumulative对照都取得同一class mask、报告clock、timer、H与O；只替换长期表示/控制机制。否则测到的是额外信息优势。Class B新ε=.2在所有方法中一致；不得与旧ε=.1结果混表。

## 6. 学习目标与时钟草案

- decision step：实际UL opportunity；一次选最多一个合法packet或允许的idle。新算法仍调用同一G4执行链。
- receiver update：deadline批次与固定CQF时间区间，sender只在report release后重放，不修改物理时钟。
- 收益：决策窗口内新增真实on-time delivery数，episode尾部drain，late不给成功奖励。
- 约束cost：g_avg=M−εN；g_time=(U−ηΔ)/T_ref，保持向量，不提前合成单一统计指标。
- critic：收益和合同有效的vector cost channels，共用同一因果observations；不享有oracle teacher状态。
- credit：记录UL action、已知H/O、packet IDs、receiver报告区间；cost在合法报告收到后进入相应已发生transition的return计算。训练归因按预先登记时间窗，不能重复回填同一miss给多动作、不在动作发生前用未来label。一般长窗credit实现仍待验证。
- 训练episode：有限业务段，不清空持续业务债务；独立业务episode显式初始化。末尾等所有到期包和合法reports结算，partial/pending状态不可消失。
- objective：基础delivery收益与实际向量constraint returns结合；G是action-dependent结构化先验，真实cost是另一个结果通道，不以模型预测代替实际SLA。

PPO/actor-critic最终数值优化配置尚未实施；本轮明确架构/目标与因果合同，不冻结未经验证的optimizer、loss权重或checkpoint。

## 7. 学习与认证的下一步边界

目前8C-3A/B满足局部数学准入：合同、VQ、可行见证、有益O、可解释guidance、因果报告规则。可进入**8C-3C最小网络/observer adapter实现与无训练测试**，本轮不实施网络或训练。

正式训练前必须完成：

1. 一般pending-report belief/保守特征实现，并对未知未来结果做泄漏测试。
2. structured actor与class mask、vector cost/episode drain、state permutation、VQ-response与H反例通过。
3. opportunity复杂度预算与超窗行为冻结；不能以当前全状态DP在线代替新RL。
4. 预登记开发/held-out场景、seed、预算、指标、吞吐退化上限与停止条件，冻结算法/参数哈希。
5. 同信息对照至少H-only、scalar Z、vector(Z,Y)、H+O无VQ、结构化H+VQ+O，以及同结构EWMA/cumulative、固定O规则、DP小规模teacher、EDF/FDRS；避免同时改信息/架构又归因Z。
6. 未完成新颖性近邻全文继续标unknown；训练可作研究开发，不等于自动认证新颖性或G8。

若简单O规则很强：它继续作为强baseline/teacher，RL仍研究高维、动态、多合同近似；不预设RL必胜，也不改变固定题目路线。

## 8. 三个创新点的证据匹配版本

1. **建模**：面向R20研究抽象的无线—TSN整数事件模型，进一步支持混合流合同、per-flow deadline、平均SLA、survival/time availability、因果报告与异构VQ。业务来源/研究假设明确，不包装成冻结6G标准。
2. **方法（研究目标）**：针对混合流长期异构SLA与即时共同服务机会的耦合，研究由平均deadline债务和服务不可用时间债务构成的异构虚拟约束状态，并以反馈—重传—CQF联合机会条件化虚拟债务，引导结构化强化学习调度。
3. **分析**：单包H与joint region的差异、action externality、平均miss与time availability非冗余、物理可行下界/见证、有限window/regret/complexity、VQ冲突与因果观察边界。

当前方法创新仍是明确目标与无训练机制证据，不写成“已证明新RL显著优于替代统计”。多VQ/漂移/有限rollout已有强近邻，原创性、独立性能与队列稳定性均未认证。题目固定，G8仍false。
