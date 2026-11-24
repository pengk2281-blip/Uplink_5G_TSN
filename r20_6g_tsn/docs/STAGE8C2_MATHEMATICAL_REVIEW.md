# Stage 8C-2：业务合同、联合机会与精确控制筛选

2026-10-04。**G1～G7=true，G8=false；C1/C2本轮均不进入8C-3。** 没有训练、网络、checkpoint、正式83场景或生产参数修改。数学差异成立不等于新方法/独立性能成立。

## 1. 本轮事实与来源

入口 `artifacts/stage8c2/entry.json` 保护9652文件，涵盖原R16代码、旧G1～G7、旧PPO/FDRS/所有VQ路线以及8C-1产物。新研究完全放在 `research/stage8c2/`、`artifacts/stage8c2/` 和新增文档。

独立数学 `exact_control.py` 从冻结JSON读取原始值，用Fraction转换一次tick；**不调用G2 helper、G4或RL求结果**。后置 `kernel_crosscheck.py` 才将独立结论与原内核逐tick比较。`run_cases.py` 给出21组/41项精确检查；后置内核20次确定性回放/23项检查。总计本轮64项检查通过；这是新增研究检查，不能与旧584项测试简单合并成“648项全套测试”。旧584项全套通过是历史证据，本轮未重跑含训练smoke的完整测试。

近邻见 `VQ_NEAREST_NEIGHBOR_MATRIX.md`。本轮完整补读dual-mode与optimized-survival两篇机构作者稿；Choi burst-VQ与Yang enhanced Multi-CQF仍有全文访问缺口，明确限制新颖性结论。

## 2. C2选定的准确语义

先将当前草案定义为**更新截止时刻的连续失期超限频率约束**，不是未经证明的标准communication-service availability，也不是永不发生中断的硬保证。

对flow i，按生成序号n记录报文；deadline结果确认后 (m_{i,n}=1) 表示未按期。恰好deadline交付算成功；late delivery和重传最终交付不撤销已确定miss。研究例中deadline小于period，标签按序可结算；若未来deadline交错，须先缓存结果按生成序号结算，不能按收到报告顺序重排历史。

\[
b_{i,n}=\begin{cases}0&m_{i,n}=0\\b_{i,n-1}+1&m_{i,n}=1\end{cases},\quad
e_{i,n}=\mathbf1\{b_{i,n}>K_i\}.
\]

K是**最多容忍的连续失期数**。b是当前run状态，**不是VQ**。e计“这个更新时刻处于连续失期超限”的样本；长burst可产生多个e。若要计“新的中断事件”，应改用首次穿越指标，该合同与当前e不同，不能混用。

\[
\limsup_{n\to\infty}\frac1n\sum_{j=1}^n e_{i,j}\le\eta_i,\qquad
Y_{i,n+1}=[Y_{i,n}+e_{i,n}-\eta_i]^+.
\]

Y单位为超限更新样本等价债务；只在**已知deadline outcome后**更新，每包一次。空调度机会不产生样本、不凭空偿债。episode不是业务reset；长期实验须继承b/Y，只有明确独立业务初始化才清零。无线不可控miss仍计入真实合同，不删除。

由截断递推：(Y_n\ge Y_0+\sum(e-\eta))。若**另行证明** (Y_n/n\to0)，才有上述长期频率界。当前没有证明稳定性；数学条件关系不等于算法保证。

### 2.1 两层状态及预防边界

- b：当前是否快到连续中断边界，成功后清零。
- Y：长期是否经常违反超限频率预算，单次恢复不能立即抹平全部债务。
- 可定义风险标记 (r_i=\mathbf1\{b_i\ge K_i\})，或下一失败的超限增量，作为**非VQ风险状态**。
- 采用b>K语义时，下一miss首次触发违约的边界是 **b=K，不是K−1**。已超限时是恢复状态。

只在超限后增长Y是合法的反馈；不能单靠它预防第一次不可逆损失。近边界的因果保护由b/H负责，不能虚构提前已发生的violation debt。

### 2.2 已发生损失与未来偿债

Y后来下降，表示长期频率预算被正常运行摊薄；历史e、shutdown、安全降级或控制损失不被撤销。Case C2-07中一次e=1后19个正常样本，Y从0.9回0，但历史中断仍为1。**Average violation budget不能保证每次业务不中断。**

## 3. 业务来源与K/η：能推导到哪里

来源为已归档 [3GPP TS22.104 V16.5.0](https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/16.05.00_60/ts_122104v160500p.pdf) 的Table5.2-1、Annex C.3；这是可复用的工业业务来源，**不是Rel-20冻结6G空口参数**。

| 拟用类别 | 可追溯业务事实 | 研究取值/缺口 | 当前模型适配 |
|---|---|---|---|
| A 周期运动控制 | 表5.2-1 PDF15/印刷14：20byte、2ms transfer interval、2ms survival time，端到端deadline<period；availability 99.9999%～99.999999% | D=1ms沿用旧研究deadline，属于研究映射；标准未直接给当前e的η。K=1可追溯N17的S=(M−1)T、M=2 count convention，**不是普适标准换算** | 256bit PDU≤350；2ms周期可用现有显式trace，未改冻结4ms主配置；p=.1不能宣称达标 |
| B 一般周期实时控制 | 表5.2-1 process closed-loop：20byte、period≥10ms、survival time0、deadline<period | 10ms是允许范围端点；只保留miss-ratio合同是研究抽象，不能说标准忽略survival；ε仍需业务SLA | 可容纳；不需改radio/CQF；未新增正式场景 |
| C 监测/事件业务 | 表5.2-1 PDF16：process monitoring 20～255byte，100ms～60s，survival≥3周期；§5.3定义aperiodic deterministic | 20byte/100ms是范围端点；soft/event合同需明确研究映射；不能把标准的aperiodic deterministic说成best-effort | 20byte可容纳；随机未来arrival不得提前放入控制窗口 |

50byte/0.5ms运动控制行不适配本配置：62byte PDU=496bit>350，孤立首传最小0.625ms也超过0.5ms。不能挑标准业务表数值后略过物理可行性。

### 3.1 时间survival与计数K不能直接等同

Annex C.3的timer始于**第一个预期消息deadline未满足**，超过S后通信服务不可用；恢复通信与恢复应用也不同。以固定T、相同deadline偏移、没有新成功的run为例，第n次miss deadline已过时长为(n−1)T。若严格“超过S”，采样时刻判定为 ((n−1)T>S)，而非无条件 `n>floor(S/T)`。

本轮T=S=61440tick(2ms)，第一个miss deadline30720：第二个miss deadline92160的elapsed等于S；严格超过发生在92161。第三个deadline153600之前已不可用。因此 `K=floor(S/T)` **不能不带采样/等号约定就当标准定义**。N17的M=2允许一次失败、第二次失败进入outage，是该论文的count abstraction。两者在临界时点须单独映射，标准还允许以最大连续失败数表达survival，但不指定本研究K。

标准availability是**累计downtime/总时间**。C2-10中相同F/F/S、相同e=1与三更新，第三包在142080或153600交付，均按期；downtime却分别49919或61439tick。故**η不能直接设成1−标准availability**。

若业务选择标准时间availability合同，需另立时间单位的约束：
\[
Y_i^{time,+}=[Y_i^{time}+U_i[t,t+\Delta]-(1-A_i)\Delta]^+,
\]
U为因果已发生的不可用时长，单位tick。这只是经典VQ按标准指标正确实例化，**不作为新C4或原创递推**，本轮未实现。不能与当前按更新计数Y混称。

**最终来源分级**：20byte/T=2ms/S=2ms是standard_explicit；D1ms和精确无jitter研究映射是research_assumption；K1为literature_value且需合同确认；**η=unknown**。精确反例中的η=.1、K1/2只作逻辑示例，未进入正式profile。p=.1、最多2attempts仅冻结无线假设；即使独立更新各有两attempt，连续两更新双失败仍有1e−4概率，不能承诺标准极高availability。

## 4. 平均SLA与连续超限的严格非冗余

S=0、F=1。10更新历史：

- A=`F S F S S S S S S F`
- B=`F S S S S S S S F F`

二者N=10、M=3、ε=.1、原Z=2、累计率=.3，A的b=1、Y=0；B的b=2、Y=.9（K1/η.1示例）。平均合同相同，超限合同不同。EWMA分别不同，**不声称EWMA必然看不见burst**。

### 4.1 “相同EWMA”的红队检查

共同初始化、相同长度、β=1/2、未舍入的二进制历史到EWMA是单射；枚举全部4096条12步历史没有精确碰撞。不能编造“相同精确EWMA不同run”。

可计算的有限精度反例：A=`S×10 F F`，B=`F×10 S F`，EWMA为3/4与3071/4096；**报告到两位小数均.75**，b分别2和1，K2下下一miss仅A跨界。这是量化统计丢失信息的例子，不是对所有EWMA的反证。给EWMA控制器同一个b后，该差异消失。

## 5. C2精确决策与同信息对照

冻结第一UL机会7688，只有一个PDU名额；两包deadline相同，H均可达。流A平均Z=4、b=0，流B Z=2、b=1，K均1。

- 平均债务weighted-success DP选A。
- 最小化下一更新超限的DP选B。
- 选A时预计超限数1；选B时.1（无线p=.1）；相同总成功数.9。
- DBP式边界距离也优先B。给Z、EWMA、累计率相同的b/H/合同，使用共同临界保护后**都选B**。

因此：**不同业务目标会需要不同决策；新Y没有在这例中表现出不可替代的算法优势。** C2有独立问题价值，不等于burst保护或VQ递推新颖。

相同b=1但Y=[1,3]时，Y-weighted超限cost的DP优先长期超限多的B。可解释长期约束预算作用；经典多约束drift也能表达，不足以称原创。反例、每个root action价值、完整条件见`exact_cases.json` C2-01～10。

## 6. C1因果联合服务区域

在当前tick t，仅用**已生成且当前已知**包集合P_t，以及冻结UL/反馈/CQF/deadline；不把未来周期流的未生成包直接送入G1控制视图。窗口W=[t,t+h]中的策略集合Π_W须：

1. 每次只取当前已准备、容量满足、资源合法、deadline可达的包或idle；不同时占一资源。
2. 一次失败后等反馈+重新准备，最多2attempts；只有已收到反馈能影响续策略。
3. CQF严格入队边界与`delivery<=deadline`不变；无未知背景到达。
4. 随机计算使用冻结iid模型p=.1，而非未来实际TB序列；期望不等于物理保证。

令X_i^π为已知窗口包中flow i最终按期数，n_i为当前窗口纳入完整deadline结算的flow i包数。正式定义：
\[
\mathcal S_t(W)=\operatorname{conv}\{(\mathbb E_\pi X_1,\ldots,\mathbb E_\pi X_F):\pi\in\Pi_W\}.
\]

随机化给出convex hull；这表示**期望按期包数向量**，不是每流独立最大概率向量。已发生失败的retry状态可以作为入口，但只使用反馈已知结果。当前独立求解器若feedback尚未在下一decision前到达，会拒绝而非oracle分支；这种窗口需未来belief-state扩展。CQF可能拥塞的窗口也拒绝，不能把本简化结果外推。

## 7. 债务单位与joint repayment region

普通Z单位为miss-equivalent packet debt。对已知窗口：M_i=n_i−X_i，因此线性净约束余量为
\[
c_i^\pi=\epsilon_i n_i-\mathbb E_\pi M_i
=\mathbb E_\pi X_i-(1-\epsilon_i)n_i.
\]

**这是本草案原式正确的方向**，但可能为负；不能直接叫“多少服务包”。成功一包相对于miss使g少1，但相对于零债务基准的净偿债预算只有ε（且反射会截断）。概率必须乘对应包数，不能直接把概率与Z相加。

\[
\mathcal C_t=\{\mathbf c: \mathbf c=\mathbf x-(1-\boldsymbol\epsilon)\mathbf n,
\ \mathbf x\in\mathcal S_t\},
\quad
\mathcal D_t^{net}=\{\mathbf d\ge0:\exists\mathbf c\in\mathcal C_t,\ c_i\ge d_i\ \forall i\}.
\]

若Z属于D，意味着存在有限窗口策略能提供覆盖当前债务的**线性期望净余量**；不是样本路径债务清零或长期最终可偿还证明。Z不属于当前窗口D，不能据此删除历史债务或永久不给服务。

实际反射后可定义另一个对象：
\[
\mathcal A_t=\{(Z_i-\mathbb E Z_i^{end})_i:\pi\in\Pi_W\}.
\]
它依赖Z初值、各packet结算顺序；**不等于C**。Z=.05、ε=p=.1、一个机会时E[g]=0，E[Z_new]=.095，实际期望变化**增加.045**。只用`clip(E[g])`会错。

## 8. 联合资源的最强反例

两当前包、机会7688/20856、均1ms期限，每包单独首传失败可retry，独立成功率.99。

- 两流各自承诺.99需要总期望1.98；两个共享机会的总期望按期数上界1.8。
- 因果优先A：A成功后发B，A失败反馈后retry A，得到(.99,.81)。对称策略(.81,.99)。分发首传为(.9,.9)。均合计1.8。
- ε均.1，则前两净余量为(.09,−.09)、(−.09,.09)，不能把独立边际`.09,.09`拼成联合偿债承诺。随机混合能平衡为(0,0)，不能双方严格正。
- 高债务包deadline19199已不可达，即使Z10也不能重入合法集合；低债务可达包有服务价值。
- 一个较低Z包只有首机会，另一个较高Z包可用两机会：服务前者再后者期望1.8，先服务后者至多.99；raw debt sorting错过真实机会。

此时独立偿债cap给首包0、后包.09，反而倾向错误选择。这说明**只看可偿债边际也不够**，必须action-conditional joint control。

## 9. P1/P2/P3与精确控制

| 压力草案 | 单位/边界 | 本轮反例 | 决定 |
|---|---|---|---|
| P1=Z | miss-equivalent debt；随Z单调 | 无当前可达机会/最后机会时需H与联合动作条件；原始largest-debt-first已有 | 保留经典baseline，不称新机制 |
| P2=min(Z,C_i^opp) | 若C为正净余量则单位匹配；但独立max不可共同实现 | 单次成功机会ε=p导致cap0，却仍应服务；边际排序可错过最后机会 | **淘汰独立边际cap控制公式** |
| P3=Z/(C_i^opp+δ) | 若δ与C同债务单位，则dimensionless | C0时比值巨大，可能优先完全不可服务流；δ不能凭空当无单位数 | **淘汰该未经理论约束的ratio控制** |

精确baseline对每个合法action递推 (V_k(s)=\max_a\mathbb E[V_{k+1}(s')])，可用weighted service、terminal reflected queue、burst cost等**预先指定**目标。Z/EWMA/cumulative均使用同一当前包/H/b/资源窗口，只替换历史权重。例中Z/cumulative选A、EWMA选B，选择不同但总期望都1.8；不能以Z目标的结果天然宣称Z赢。

3包/4机会：22682种不同期望服务向量，1181个memo状态，最优总成功29439/10000=2.9439。穷举support function与Bellman完全相等；CPU为诊断，不进事件时间。小例简单risk/index已有效；**RL不是必需条件**。规模复杂只是后续近似控制动机，不能证明RL优于DP/index。

## 10. 混合业务与向量VQ

可以为A保留(Z_miss,Y_count)或明确时间availability队列，为B只使用研究选定miss SLA，为C按实际soft合同选择；class aggregate若仅逐流同目标加权和，是冗余，需独立业务预算才增队列。普通多约束向量VQ本身已有，不应包装成原创。

`D_rep`、H、b/r都是派生机会或风险状态；只有Z/Y具有真实约束递推，不能把全部分量叫虚拟队列。当前允许概念向量constraint state，但**没有实现C1+C2融合控制、没有新risk queue、没有新C4**。

## 11. 候选淘汰/准入表

| 候选 | 业务必要性 | 数学非冗余 | 决策非冗余 | 文献新颖性 | 可实现性/扩展 | 进入8C-3 |
|---|---|---|---|---|---|---|
| C1联合机会条件化债务 | 平均SLA已有业务语义 | 联合区域相对独立H非冗余；不是新queue | 精确joint control有意义；简单P2/P3反而有错误 | finite-horizon drift/debt region已有，高重合；本链新定理未形成 | 小例可精确，规模增长；当前内核可验证 | **否；淘汰“新VQ”身份，保留oracle/分析工具** |
| C2更新超限频率VQ | survival/burst有权威依据；η业务预算未闭合 | 平均miss与run超限独立；时间availability又是另一对象 | 最优action可反转；同信息DBP/风险保护匹配 | burst-aware/weakly-hard/dual-mode已覆盖大部分；Choi全文待闭合 | b/Y可在deadline observer实现；时间版本需新业务observer，不能改原physics | **否；业务研究优先，暂缓算法准入** |
| C3分域预算向量 | 无可操作CQF拥塞，本轮无新增证据 | 尚未闭合可控独立合同 | 未证明 | 未认证 | 保持暂缓 | 否 |

用户要求的十个准入条件未全部满足；不因为已有投入就准入。主要剩余不是训练量：**C2 η/指标合同、最近全文及不被DBP/finite-MDP覆盖的具体贡献**。C1目前缺新的控制律/定理，不能靠改名进入。未发现满足更严格条件的C4。

## 12. 题目、创新点与下一步

工作题目保持；现在不定稿“虚拟队列引导RL”。如果后续只需exact/index，应删除RL性能承诺，再考虑《面向6G-TSN混合业务存活约束的虚拟队列调度研究》；只有发现可扩展学习控制确有必要时保留强化学习。未改正式题目文件。

三层结构可保留为**研究方向**：①跨域整数模型与异构业务合同；②仅在明确存活合同/同信息经典对照之后才能提出新控制方法，当前不宣称已升级；③联合可行域、平均/连续/时间指标分离、反射边界与不可控失期下界分析。已有失败及条件性正结果继续留作边界证据。

**8C-3的条件清单（当前尚不执行）**：

1. 取得两篇最近邻完整正文；逐式排除已有burst-VQ或同一控制律覆盖，失败即淘汰而非训练。
2. 业务明确选择count-overrun SLA还是time-availability SLA；确定相应K/η或S/A来源，显式定义晚包、业务恢复、label/report/跨episode边界。保持冻结p=.1的不可达标准目标如实报告。
3. 若仍有可验证缺口，**最多实现一个业务observer**：b与已发生e/Y或timer/down-time Y，接口参数化；原UL/CQF/失败/deadline不变。新增same-information DBP、经典multi-constraint drift和exact控制对照。
4. 先验证业务指标、因果性和控制差异，再考虑扩展；不能直接跳到C1+C2+RL。

本轮完成8C-2的数学/精确控制筛选，带明确全文与业务合同限制；**不将8C-2“有产物”记为8C-3准入，更不改变G8。**
