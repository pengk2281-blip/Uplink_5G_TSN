# Stage 8C-3C：结构化VQ-guided RL最小实现与无训练验证

日期：2026-10-05。正式题目保持《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。本轮不训练、不执行认证集、不修改G8；新证据在`artifacts/stage8c3c/`，新模块在`structured_rl/`。

## 1. 实现与信息权限

| 层 | 文件 | 输入/行为 |
|---|---|---|
| 公共合同 | `contracts.py` | 3A/B新Class A/B；历史ε_B=.1单独标记 |
| receiver测量 | `receiver.py` | 已发生deadline/delivery；真实U积分；不能由actor访问 |
| observer | `observer.py` | 仅generated metadata、Context、released report；raw Fraction债务/水位/缺失mask |
| 联合机会 | `opportunity.py` | 已生成报文、公开calendar/规则/p=.1；固定当前动作+H-protected EDF概率推演 |
| 结构化actor接口 | `actor.py` | 分离physical、constraint、opportunity encoder，显式cross-flow guidance；torch实现隔离在新增`rl_training/stage8c3c_actor.py` |
| G4外层adapter | `adapter.py` | 新测量70/release35事件；继承G4物理执行，原事件优先级表不变 |
| vector结算 | `transitions.py` | UL clock、released vector labels、实际按期reward、终端FLUSH |
| 同信息比较 | `comparators.py` | 新Z/EWMA/cumulative共享class/timer/Y/H/O；旧policy保持native输入 |

actor/observer不持有simulator、future outcomes、private trace、receiver、DP对象。报告释放前不调用真实状态补齐。已知业务合同/calendar允许公开，不把预加载trace的未来arrival当成已知packet。

回归审计发现旧准备阶段validator禁止迁移工作区直接导入torch/numpy。遵循现有Stage6/8的runtime隔离结构，将本轮新actor张量实现放入新增外部runtime文件，迁移工作区仅保留显式接口；未修改或绕过旧validator、生产逻辑和历史runtime。新测试从同一runtime取得张量API。

Class A每flow输出Z、Y、已报告receiver timer/state、SLA、pending/watermark及显式Y mask；Class B输出Z、SLA及Y不存在的mask。原始Z为packet debt、Y为tick debt；网络入口分别使用Z/1 packet和Y/T_i，不混加不同单位。

## 2. H优先级与Opportunity

首先使用原G4合法candidate；再按H排除无成功可达路径，优先保护last nominal opportunity，其次last retry-preserving opportunity，其余可达动作和允许idle保留。Z/Y、utility和O均不能解开mask。竞争时不声称所有包都能同时受保护。

O每行来自一个共同的因果策略：强制当前动作，后续固定H-protected EDF（deadline、ID），最长4个公开UL机会，Fraction分支整合无线失败概率。idle行只作公共反事实基线；idle被H禁止时仍能作为特征参考，绝不能被最终policy选择。

输出为每action×flow的E[X]、E[U]及相对idle的ΔX/ΔU。U截止于有限forecast accounting end，不生成未来报文。pending不确定时相应time delta被保守抑制。只在已冻结无background CQF、iid、已知报文窗口中使用；更密反馈未就绪/显式CQF竞争窗口拒绝，不能静默退回oracle。

这是固定策略的联合均值压缩，**不是完整joint capacity polytope，不是DP最优Q，也不是独立per-flow容量最大值**。G4最大无线产出间隔与CQF服务规则的原边界仍适用。

旧CQF-only回归事件可直接通过原G4和新receiver报告结算，late仍为late；外生交付不捏造一个RL动作credit。若未来场景同时含无线决策与未结算外生CQF竞争，本O接口明确拒绝：它不读取私有future CQF状态补齐。该范围必须在后续评估中显式标记，不能以本轮Go冒称已支持所有83个历史overlay的预测模型。

## 3. Actor结构和公式

```mermaid
flowchart LR
    P[Packet / H / public phase] --> E[Physical encoder 20→32→16]
    E --> U[Learned utility readout]
    Q[Reported raw Z / Y / class masks] --> C[Constraint encoder Z and Y/T]
    O[Joint probability rollout] --> V[Opportunity encoder ΔX and ΔU/T]
    C --> G[Cross-flow signed contraction]
    V --> G
    U --> S[Utility + guidance score]
    G --> S
    H[Physical + H legal mask] --> S
    S --> A[Masked softmax / sampled action]
```

physical encoder为共享20→32→16 Tanh MLP，加16→1可训练utility readout，共1217参数（float64参数9736 bytes）。Physical输入包括age、remaining deadline、readiness、attempt、H_now/H_skip、资源、公开phase、class/SLA、已报告receiver/pending；**不包含Z/Y**。Constraint和Opportunity分别保留有单位解释的坐标，未把全部输入concat进一个MLP。

cross-flow contraction：

`G_a = Σ Z_i ΔO^X_ai − Σ_ClassA (Y_i/T_i)(ΔO^U_ai/T_i)`。

符号与3A/B一致：更高Z增强有效服务，增加Y增强减少DOWN时长的动作；Class B没有Y项。raw债务和贡献逐flow可打印。`score_a=u_θ(a)+G_a`，最终仍在mask中采样，不使用guidance argmax作为生产策略。

初始utility readout置零，physical encoder按seed确定性初始化，目的是不让随机utility干扰**无训练机制方向审计**。这不构成已学会调度的证据。readout具有非零可训练梯度，forward/autograd检查均不更新参数；后续RL须真正学习utility。初始checkpoint包含参数/RNG/config/hash，optimizer_steps=0；不是训练checkpoint。

## 4. 无训练证据

| 核查 | 结果 | 限定 |
|---|---|---|
| 464已登记小状态 | 所有对应服务行Fraction完全相同，实际actor guidance动作相同 | 与旧独立固定策略reference交叉，而非teacher Q输入 |
| teacher agreement | 自由DP451/464，同H DP463/464 | 原残余反例保留；不宣称全局最优 |
| 五类A–E冲突 | 实际actor/guidance/共同目标下DP方向一致 | 短窗/延长deadline的诊断fixture单独标记，不修改业务合同 |
| Y=0反边界 | 保留，首次中断未凭空得到硬保护 | 不声称availability硬保障 |
| 机会时间坐标 | 独立receiver event积分与固定概率续策略的ΔU相同 | conservative mask限制如实记录 |
| 单包首传/重传 | 19200 / 30720 ticks逐tick复现 | deadline等于delivery为on-time |
| 6开发场景×重复 | 12次确定性G4回放，动作/概率/物理日志相同 | 不是训练，不是方法排名 |
| kernel交叉 | 同一决策通过原ScheduledSimulator得到相同交付/CQF/attempt结果 | 原G4源码不变 |
| receiver/VQ | 独立旧积分实现与新U/Y/Z/全部N一致 | 时间不是packet count |
| 未来信息 | future TB/arrival前缀变化、release时钟、伪未来报告/feedback拒绝等通过 | DTO及capability边界，非任意进程安全隔离证明 |
| 数值 | 0、大Z/Y、空/单/多候选、CQF边界稳定；masked logits内部−∞，JSON记录null+mask | raw scores与softmax必须有限，无NaN |

本轮64项新单元测试；同时重跑无训练核心回归及3A/B定向测试，详见`tests.json`。历史584项普通/正式完整测试为继承证据；完整discovery包含训练smoke，本轮不执行，不能写成已重跑全部648项。

## 5. 复杂度与适用边界

每次记录candidate/action/flow数、节点/分支、depth、O CPU时间、actor forward时间。硬限制：candidate≤8、active known packet≤16、H window≤128、O node≤10000；超过即显式报错，不静默截断候选。

本机1/2/3/4/8 candidate探针分别为20/58/102/135/255节点，depth=4；输出2(Actions×Flows)个均值坐标。Fraction概率分支相同；不是完整指数状态空间oracle。

带tracemalloc的计时大约从1.4 ms到143 ms，8候选Python峰值约326 KB；数字依运行变化，当前精确O作为**离线仿真/小开发训练输入**可用，不能称满足125 μs或1 ms的部署计算时限。G4沿用CPU耗时不加入event ticks的研究语义。torch native allocation不包含在tracemalloc中，参数bytes单独列出。需要低延迟部署时必须另做近似/蒸馏一致性验证；本轮没有增加该机制。

## 6. 开发/认证与同信息消融

运行机制证据前已冻结：6开发trace、6新认证trace、旧83-suite hash、训练plan和A0–A5/E+O/C+O消融。新认证trace本轮不回放；旧83是已见回归集，不冒充独立held-out。

开发families：正常、phase、joint、availability、recovery、stress。Class A/B基本业务参数不变；recovery通过有始有终的额外周期session制造短时过载，每session仍保持其业务周期。stress允许物理不可行，必须标记，不能承诺通过调度修复。

新同信息统计对照保留class、survival timer、Y、H、O、报告延迟和基础网络，只替换平均债务表示：Z / positive EWMA excess / positive cumulative excess。旧PPO/FDRS/EDF通过native adapter原语义不改；不能宣称旧31维PPO已经具备新O信息。FDRS仍为paper-level reimplementation、R20 adapter、R1 timing assumption。

primary/secondary、配对统计与禁止根据认证结果修改规则见`statistics_protocol.json`；architecture/source、未训练初始参数及协议hash见`implementation_freeze.json`。

## 7. 准入含义

3C的Go只表示observer、报告、H、O、guidance、数值、vector结算和冻结协议通过无训练审查，可以在下一阶段按固定42/7 seed与每seed 6 episode预算开发learner。**本轮optimizer step=0、认证回放=0，G8=false**。

8C-4仍须实现训练端vector critics/GAE/update，检验学到的utility是否使用VQ/O，以及两seed开发Go；该Go之后才可冻结训练产物并启动新认证集。不能从零初始化guidance方向推导VQ独立性能、稳定性或原创性。S09/S16全文新颖性闭合仍是后续限制。
