# Stage 8C-3B：Opportunity-Aware Virtual-Queue Guidance

2026-10-04。C1为VQ引导提供联合机会条件；不是替代VQ或另立DP课题。结果在`artifacts/stage8c_guidance/opportunity_evidence.json`；原G4交叉证据在`kernel_evidence.json`。不训练RL、不认证性能。

## 1. 从联合区域提炼实际特征

完整区域S_t={E_πX: π非预知且符合当前共同资源、反馈、重传、CQF与deadline}无需作为网络输入。先定义可计算近似：

\[
O^X_{aj}=\mathbb E[X_j\mid a\text{当前执行},\ \pi_{ref}\text{后续执行}].
\]

π_ref在H保护候选中采用固定EDF，deadline再packet ID平局；最长推演**4个UL机会**。仅包含已经生成并当前已知的packet、公开calendar/CQF服务、历史反馈、p=.1的iid模型概率。分支成功/失败只是假设分布；续动作在反馈已经能够到达后响应。参考策略不优化Debt、不调用Bellman maximum、不读取真实future trace。

每个候选动作对应一行联合期望服务向量。行内所有flow坐标来自**同一因果策略**，因此在相应有限窗口的联合可实现区域内；不把独立per-flow maxima拼起来。矩阵只有(A+1)×F个服务坐标，不是完整多面体。可进一步在guidance端聚合成每动作“自身服务”和“债务加权外部机会影响”两个量，保留跨flow项。

Class A可并列O^U_aj=同一策略下未来窗口DOWN duration预期。它使用已经报告的survival计时状态；若报告之后有pending状态，须使用合法belief/区间而非未报告真值。本轮只在初始报告状态明确、无pending旧恢复的冲突案例实现O^U代数验证；一般belief尚待实现。

归一化机会等级R可先取“无合法路径/只有一次成功/保留retry”，但**独立H等级不能替代O的跨flow外部性**。实际偿债量仍以E X−(1−ε)n等signed增量表示；不能把O概率直接当可偿还Z上限。

## 2. 最强解释：跨flow边际机会，而非自身可服务概率

严格例：A D61440，B/C D56400；共同UL starts 7688、20856、38408、51576；delivery为19200、30720、49920、61440。Z/共同缩放权重=(1.1,1,1)，独立H_now/H_skip全为2/2。

| 当前首动作 | 固定H+EDF续策略的(E X_A,E X_B,E X_C) | 债务加权预期服务 |
|---|---|---|
| A | (.99,.99,.81) | 2.889 |
| B | (.9729,.99,.981) | 3.04119 |
| C | (.9729,.99,.981) | 3.04119 |
| idle | (.9,.99,.81) | 2.79 |

从A改B的边际服务是**(−.0171,0,+.171)**。少量牺牲A仍有后期机会的服务，保留C共享重传窗口；加权净增=.15219。只看当前被选packet自己的成功概率，A/B同为.99而A债务更高，仍会错误选A。最有解释力的O是**action-dependent joint service externality**，不是“高Z×自身成功概率”。

参考续策略不是由DP挑选；恰好该例与DP达到相同值不证明全局最优。G4全部64iid尝试组合×3固定规则=192确定回放，完整期望：Raw Z 2.799；Z+H 2.889；Z+H+O 3.04119，独立树计算/G4差0。全生成分母保持3，overflow0。

在同一严格例，L=1/2/3机会推演均选A，L=4才选B。这说明仅短视当前成功/单次H没有看到CQF截断后的共同retry损失。**4是该例第一个有效测试窗口，不能宣称对所有状态都最小充分**；本轮在运行前登记固定4，不作性能挑窗口。

## 3. 系统枚举与regret

运行前`protocol.json`登记：2/3flow；3/4UL机会；deadline取所有delivery截止索引的Cartesian product；两个权重排列(1.1,1[,1])/(1,1.1[,1])；首flow fresh/已尝试一次；共464状态。不是从结果筛选有利状态。所有当前包已知，不引入未来arrival，反馈在下一UL前返回。

公共目标EΣZ_j X_j。首动作regret=V_DP−Q_DP(a_rule)：后续统一采用最优**因果**续策略，因此测的是首动作信息损失；不等于整个heuristic长期性能。平局中任何最优首动作计为一致，不要求packet ID完全相同。

| 规则 | 与无H额外保护的合法DP最优首动作一致 | 平均首动作regret | 最大regret |
|---|---:|---:|---:|
| Raw Z | 289/464=62.284% | .261185431 | .9 |
| Z+H | 447/464=96.336% | .001602543 | .171 |
| Z+H+O | 451/464=97.198% | .000234698 | .009 |

O增加4个一致状态、平均regret降约85.35%，主要减少少数大损失冲突，**不是大幅普遍action改善**。由于H有预登记保护tier，另跑同H约束teacher：Z+H 459/464，Z+H+O 463/464。这比仅和自由DP比较更公平；H保护本身不等于对任意加权service目标全局最优。

仍有一个同H oracle不一致例：3flow、4机会、deadlines=(61440,61440,49920)、weights=(1,1.1,1)、A已有一次尝试。O选A，最优选B/C；首动作regret=.0009。**固定EDF续策略仍会漏掉可优化续动作**，不得将O认定为充分统计量或DP替代定理。它提供可解释近似与RL设计动机，未认证held-out性能。

## 4. H保护与idle

沿用原tier：最后nominal机会优先，再最后retry-preserving机会，再其余；多个同tier才由债务/联合机会排序。O不能解除H保护让高Z不可达包进入。idle在无关键保护时仍是可选动作，避免回到“无条件删除idle”；旧59次固定续策略idle较好的证据不能称全局必要。

本轮保护比较使用相同H tier和物理candidate集合，报告无约束teacher和同H teacher两种范围。未来EWMA/cumulative/DBP控制必须拥有相同O、H、timers/class/报告延迟；不能把O只给新方法，再把信息增益冒称VQ递推优势。

## 5. 可扩展性：DP teacher与有限O

本机Python、精确Fraction、tracemalloc的诊断数据：

| flow | UL数 | DP memo states | DP wall time | DP peak memory | 固定4机会O nodes/time |
|---|---:|---:|---:|---:|---|
| 1 | 2 | 11 | 见JSON | 见JSON | 见JSON |
| 5 | 4 | 9205 | .986s | 2.70MB | 165/.0468s |
| 5 | 6 | 359327 | 38.50s | 118.59MB | 165/.0683s |

完整15组合保存在证据中。CPU/memory依机器变化，不进入事件时钟。6机会DP vs4机会O存在截断差异，不能作为等精度speedup宣传。固定L时，单固定续策略约(A+1)2^L个分支，状态/特征尺寸远小于完整policy区域；若增长L仍有分支开销。H计算、FIFO/CQF拥塞状态、未反馈belief与多UE竞争会增加成本。本轮原ExactWindow主动拒绝不满足已反馈/无CQF碰撞前提的窗口，不能把局部复杂度代表完整6G仿真。

RL的角色仍是**可扩展近似联合约束控制**：学习超过固定短窗口的分配/动态权衡，借助小规模teacher验证，不要求其必然优于固定O规则。即使简单规则在小例强，仍按固定题目研发RL，并将它保留为同信息强baseline。

## 6. 新颖性与后续

[Hou/Kumar](https://arxiv.org/html/0908.0362v1)已有debt/子集可行性、ACK和重传；[异质时敏流有限状态调度](https://arxiv.org/html/2109.04784v2)已有VQ与finite-frame MDP。因此多VQ、drift、rollout或joint region本身不能宣称首创。潜在差异是冻结反馈—retry—CQF截止下的机会外部性与混合业务时间availability债务的结构化引导；全文未取得近邻仍是新颖性限制。

8C-3B形成一个有界可实现O原型、系统首动作regret、关键反例解释、复杂度与失败边界。接下来8C-3C完成actor/critic观察和guidance实现验证，不能直接以此启动新RL训练或改G8。
