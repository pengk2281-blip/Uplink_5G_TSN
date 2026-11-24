# Stage 8C-4L：有限会话SLA、合同感知VQ与RL剩余学习空间联合审查

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》

## 正式结论

**Route S = No-Go；Route R = No-Go；Outcome C；RL-D；G8=false。**

本轮完成数学语义、P1/P2规则及新P2轨迹因果审查，没有policy/actor/critic更新，没有V3，没有held-out语义访问。题目保留，尚不能由本轮结果认证题目中的RL独立增量。不能把No-Go解释为Z单flow定义错误，也不能把少量标签解释为整个R20模型无RL空间。

### 关键数字

- 7严格SLA-FNT配置，P1/P2共42完整回放，既有CRN0/1/2。
- 短会话18/18改善、平均miss下降10.486111pp；常开48观测29恶化，2次满足→违反仍在。
- 相对P0连续SLA稳定改善6/7配置；相对margin+H新增配置0/7。
- P2自然轨迹17920决策、2812多动作窗口；概率抽样364根、2292次完整P2续回放。
- ALW-CC=3、DAW-CC=3，全部同一Boundary配置，已有margin+H选中3/3；没有跨FNT重复模式。
- 新增41测试；本轮416项无训练测试全部通过。总登记975项，**没有宣称975项全部本轮重跑**：会触发policy训练的历史smoke不运行，历史产物仍受hash保护。

## 完整39项回答

### 1. finite-session与long-run关系

固定终点正分母下M_end/N_end≤ε等价于M_end−εN_end≤0。长期递推只有在N→∞且Z/N→0等充分条件下才能推出长期比例约束；有限1280ms终点不能替代稳定性证明。Class A/B的ε、η均是研究目标，标准业务值与研究时序假设分开登记。

### 2. 原Z单flow语义

正确。Z递推保留平均失期超额债务，不能说packet debt无法表达比例SLA；反射Z不等于每时刻累计净超额，最终比例满足也不要求终点Z必为0。

### 3. 真正错配

跨流raw packet债务的drift、按曝光归一化continuous ratio excess、非平滑threshold satisfaction是不同控制目标；还包括未知最终session exposure与仅四机会均值投影的边界。

### 4. Z/margin/S定义

Z为packet-equivalent反射历史债务；m=ε−M/N仅用释放报告，N=0未知；outcome S=1/(N+1)，cohort控制敏感度1/(N+q)，固定历史替换敏感度1/N，不混用。

### 5. 是否非冗余

相对单一Z确实存在非冗余摘要，A–E反例成立；但S由N确定、margin由N/M确定，不是对完整合法历史增加独立随机信息，也不互相统计独立。

### 6. deadline敏感度

success分支M/(N+1)，miss分支(M+1)/(N+1)，两者差1/(N+1)。边界指示为1{M/(N+1)≤ε<(M+1)/(N+1)}；positive-excess边际位于[0,1/(N+1)]。

### 7. availability敏感度

固定共同观测总长T*时每tick比例敏感度1/T*，time margin=η−U/Tobs。Y的单位是ticks，进入合并压力前以period归一化；未报告gap不猜真值，采用共同未知区间最不利改善。

### 8. raw guidance目标

P0更接近二次Z/Y势能的一阶债务漂移；不是直接优化worst ratio或满足流数。丢掉二阶漂移项/变动压力后的近似不等同精确全时域Lyapunov最优控制。

### 9. Geometry Gap

仍成立。精确小树存在债务势能、连续超额和threshold满足数最优动作不同；P2有统一来源也不保证与无权JE一致，红队Case B已证明。

### 10. P0/P1/P2

P0原raw VQ/H/O；P1用VQ加权自然单位positive deficit改善；P2对同一projected deficit按曝光转换为比例改善。H最高优先；P1/P2不是新VQ或RL，公式见推导文件。

### 11. P2统一来源

来自冻结VQ压力加权的projected positive ratio-excess目标族；数学来源可审计，但权重族是待验证选择，不由合同唯一确定。positive part of mean只是Jensen surrogate，不能宣称期望JE/threshold概率已精确求出。

### 12. 未来信息

在线P2仅immutable released Observation、公开合同/calendar和冻结exact O。没有最终40/80包数、真实未来TB/arrival、未释放报告或DP Q。离线反事实可以使用CRN真值生成标签，不能将其给调度器。

### 13. prefix过保护

存在结构风险，不能宣称已经消除：同一当前1miss历史在随后1或99成功后停止，终点分别50%/1%。当前FlowContract未公告最终曝光，prefix不是合同硬门槛。本轮无新增prefix mask/短流bonus，但两次常开跨界仍在。

### 14. recoverability必要性

需要用于解释高敏感度是否有后续偿债机会；当前只闭合当前已知cohort的共同均值可恢复性，最终session可恢复性未知，不把这个未知量拍成控制权重。

### 15. 联合recoverability

C_O=conv{完整H合法动作的联合(X,U)行}，所有flow共享同一行/同一混合权重。364根中41有纯行可恢复，凸混合仍41；是局部mean/fixed-H-EDF结论，非完整控制容量或最终业务保证。独立maxima(.8,.8)反例被共同资源区域排除。

### 16. short表现

18/18改善，平均失期下降+10.486111 pp，不是短流固定优先；自然竞争1579次有743次选择其他flow。

### 17. always-on表现

48个观测12改善、29恶化、7不变；2次满足→违反，0次违反→满足；未达到由2减至≤1的预登记no-harm要求。

### 18. worst表现

21宏均值P0 36.622024%→P2 28.244048%，18改善/3恶化；相对margin+H 23.913690%则21/21更差。局部正结果不能称全面优越。

### 19. positive excess

宏均值P0 5.451389%→P2 2.743056%，18改善/3不变；margin+H为1.597222%，P2仍18/21更差。

### 20. satisfied ratio

P0 69.444444%→P2 66.269841%，两磁带下降1/3流比例、其余不变；margin+H 64.682540%仅宏均值略低，不能据此忽略worst/excess全面劣势。

### 21. availability

含A的9回放time excess不变，且非普遍满足η。8378自然多动作窗口Y非零320、Y动作差异0；本轮未取得Y独立增量/交互证据，不宣称Y永远不可控。

### 22. 相对margin+H新增价值

预登记稳定新增配置0/7，No-Go；P2提供可审计合同几何映射，但没有认证性能新增价值。

### 23. Route S

No-Go。常开跨界未减半、相对margin+H未获稳定新增价值；最近邻基础高度已知，组合原创性也未认证。对应Outcome C，不继续第四规则。

### 24. 最合理CC数学形式

保留经典Z/Y，单独记录PCI_avg与PCI_time，用dimensionless VQ压力加权共同O行的projected ratio-excess改善，是本轮最清晰的候选。它不是已验收最终方法；Weighted/Jensen/未知曝光反例限制仍在。

### 25. ALW-CC数量

新P2自然根调查为3（364概率样本、2292完整续回放），不是引用4K旧B4根。

### 26. DAW-CC数量

3；两个三CRN总OT完全不变，第三为[+1,0,0]包；均worst改善1/320且其他核心约束不恶化。

### 27. 跨配置重复

没有。三根仅一个A1B1-aligned0-continuous Boundary配置；F的155标注根未发现ALW。不把抽样零当未标注总体零。

### 28. R1/R2/R3/R4

R4当前局部contract/exposure/tradeoff差异有证据；R3 O窗口外仅待验证解释，不是新缺失状态认证。三ALW无R1双约束或R2恢复模式，也不满足跨配置重复。

### 29. action controllable

3个局部差异成立：唯一根动作干预、固定已开始TB、共同未来CRN、统一P2续策略至FLUSH。只对这个条件化后续控制成立，不证明任意策略或所有未来随机过程。

### 30. predictable

未认证。worst仅4稳定正/负标签、2配置、3/1类；其余1/0/0。未满足20/3/各类5要求，不能由低CV准确率推导观测本身无预测信息。

### 31. CC conditioning提升

未出现可认证提升；raw与CC四模型的worst探索性CV均0/4，跨fold类别分离，多数基线也是0/4。证据不足，不能使用这个结果选新网络。

### 32. RL-A/B/C/D

选择RL-D：No admissible target。残差action-value/ranking/coefficient都没有跨配置、可预测、规则未解决的证据链。

### 33. Gated RL依据

目前没有已认证依据；3局部失误均margin+H可解释，oracle根标签不能用作在线gate。将来仍须在合法constraint/gap/H/O/un确定度上先验证gate。

### 34. 七项准入

Need/Freedom/Controllability/Relevance局部成立；Predictability、Repetition、Scale未通过。Scale未通过的直接证据是margin+H选中现有3/3更优动作；不等于证明它解决全部未标注问题。

### 35. 允许RL设计

不允许进入8C-5实质RL设计或训练。Route S的No-Go与Route R证据不足独立记录，不把二者混成VQ定义错误。

### 36. V3

不允许；本轮没有创建、重生成或接触任何认证场景，也未修改前序开发合同。

### 37. 第二创新点强度

可表述为：面向混合流异构SLA，利用经典VQ记录长期债务，研究合同敏感度与deadline/HARQ/CQF联合机会条件化的结构控制，并审查其长期RL增量准入。目前是机制研究与条件性规则证据，不能写已提出稳定更优CC-VQ-guided RL。

### 38. 第三创新点

可以开始形成约束几何与适用边界分析：平均/有限语义、反射/净债务、均值/非线性目标、未知曝光、联合恢复与稀疏残差。RL剩余动态协调仅候选/负准入结论，不是已证明存在的学习区域或理论稳定性。

### 39. G8

继续false。G1～G7历史哈希和正式gate复核有效；本轮证据闭合不等于方法创新/独立RL性能验收通过。

## 证据入口

- [预登记](STAGE8C4L_PROTOCOL.md)：门槛先于新结果登记，hash复核。
- [唯一P1/P2推导](STAGE8C4L_CC_DERIVATION.md)、[语义合同](STAGE8C4L_CONTRACT_SEMANTICS.md)、[单位矩阵](STAGE8C4L_CONSTRAINT_GEOMETRY_MATRIX.md)。
- [完整规则与负结果](STAGE8C4L_CC_RULE_DIAGNOSTIC.md)。
- [新P2因果残差与七项准入](STAGE8C4L_CC_RESIDUAL_REVIEW.md)。
- [最近邻全文/控制语义比较](STAGE8C4L_NEAREST_WORK_REVIEW.md)。
- artifacts/stage8c4l：42rules、42audits、364private roots、364paired branches、analysis、predictability、joint recoverability、mechanism audit、tests、review及evidence manifest。

## 强反例与证据限制

1. Weighted P2可能与unweighted JE的精确最优选择相反；正部均值不等于期望正部。公式合法不推出方法性能成功。
2. 当前margin来自已释放prefix，不是公告最终session量。一个已发生miss在将来1或99成功后停止，对终点意义不同；最终recoverability仍unknown。
3. 原等历史三包反例的动作改变含EDF tie-break因素；本轮补充固定**有效历史向量**、相同H/mask、严格非零top gap的对照，才把O改变压力/偏好从tie-break区分出来。这个证据修订没有改变P1/P2或全轨迹结果，也未新增正式业务场景。
4. 对某个固定P2续策略的CRN根干预，不等于全局长期最优策略价值，也不等于续策略不变性已证明。3条旧随机磁带不是新seed性能认证。
5. 概率样本不给精确总体ELR/DER；F样本零ALW、Y动作差异0均不可外推全模型无价值。availability的0.001标签门槛本身较η=10^-4粗，低于它的作用没有被本轮稳定标签认证。
6. 文献基础已涵盖debt、normalized/cost-gradient scheduling、跨帧SLA+帧内MDP、VQ+DRL及residual RL；不能以未找到同名/同式宣称首次。完整组合新颖性尚未认证。
7. 单合法动作时跳过重复CC几何计算是本轮诊断wrapper的无决策影响开销优化；364原动作业务终点逐项恢复。没有改冻结H/O/G4。原始source/protocol与前序结果全部保留。

## 下一步边界

本轮停在证据整理与问题准入：不新增规则权重，不以3孤立根启动gated/residual RL，不建立V3，不启动8C-5或held-out。若继续研究，必须先有新的、可独立验证的跨配置重复与可预测性证据，再正式审查准入；本报告没有授权下一次训练。
