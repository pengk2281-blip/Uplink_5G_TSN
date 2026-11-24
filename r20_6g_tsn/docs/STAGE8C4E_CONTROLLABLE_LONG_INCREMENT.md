# Stage 8C-4E：可控长期增量与因果信用闭合

题目：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。

**结论：长期动作效应存在；当前证据未支持一个可安全训练、跨trace可预测的长期残差控制器。
下一主研究方向选择C-O（联合机会摊销），仅准入离线诊断，不准入policy训练。
C-R和C-O的训练前条件均未全部满足；8C-4仍No-Go，G8=false。**

机制验证成功与增量学习失败继续分开：Z/Y/O/H、observer、报告延迟及FLUSH不改。
没有新增policy/critic更新、训练seed/episode、参数搜索或认证集语义访问。

## 1. 证据范围与定义

先冻结`STAGE8C4E_PROTOCOL.md`与9938个历史文件，再执行诊断。
六development trace的规则轨迹180窗口中，全部35个多合法动作根均进入。
共121个动作对，三种续策略、四份离线CRN tape，1248次executor回放、1452个配对标签。
补充冻结seed7 A5贪心轨迹的103次动作干预，仅用于信用祖先；补充前登记
`STAGE8C4E_CREDIT_ADDENDUM.md`。其基线完整复现既有eval。

P1=冻结Z+H+O规则；P2=冻结A1 seed42；P3=同H四机会、当前已知cohort的drift-DP。
P3不是全episode oracle；本次P1/P3的结果一致，不能冒称三个独立控制器的验证。
原trace及三份固定SHA256未来噪声补全是离线标签积分，不是新增训练seed；
已发生尝试不改，未来arrival固定。所有根动作共享packet/attempt键的未来TB值。
根公开obs/context逐次一致，未来只进入executor和事后标签。

4个实现样本、6个family、相关根状态不足以认证真实长期期望或显著性。
以下“非零”和均值均是探索性条件标签，不能当作policy提升。

### 1.1 不同单位的对象不能直接相减

每trace共同诊断截止H=最后deadline向上取整receiver cycle；物理/报告仍完整FLUSH。
短窗口h=min(原四机会终点,H)。诊断H内availability与正式FLUSH指标分开保留。

每flow的signed Z增量为M−epsilon N，packet-equivalent；
signed Y增量为(U−eta duration)/T，period-equivalent，仅Class A。
Q^O使用同时间端点的已知cohort H-EDF期望。pending/不安全timer保持unknown。
单个末尾stress根的原O终点越过H，已修正**诊断参考积分端点**并保留前后值；
原O、actor与任何executor结果完全不改。

严格分解为：

\[
\Delta Q^{long}-\Delta Q^O
=\Delta C_{(h,H]}+(\Delta C_{(t,h]}-\Delta Q^O).
\]

后一项包含短期抽样差异、未来arrival/pending和续策略差异，不能统称窗口后学习残差。
正SLA超额、满足flow数是非线性比率/阈值目标，另报告其h与H目标差；
该差也包含分母/阈值变化，不等于新增加的packet债务。

## 2. 当前动作影响长期结果的闭环路径

1. 根动作改变成功/失期；延迟报告改变Z/Y与公开N/M；后续guidance重新排序；
   后续未生成业务进入后与这些流竞争，从而改变更晚服务分配。
2. 根动作改变反馈/重传准备与资源占用，影响后续UL机会及CQF交付路径。
3. 根动作改变首个miss与恢复时刻；不可用时间跨多个report周期积分；Y改变后续压力。
4. 相同服务增量落在不同SLA margin上，造成满足/违反边界跳变。
   这是目标几何外部性，不是另一条VQ递推。

路径存在不意味着当前观测能稳定预测其排序，也不意味着修正可以同时改善全部目标。

## 3. O解释范围与真正窗口后的变化

原独立参考仍有效：同H、四机会、已知cohort的drift/services根最优180/180；
Delta C_Z=−Delta O^X，Delta C_Y=Delta O^U/T，对安全、同单位坐标成立。
没有让RL重新学习这一已解释部分。

P1四tape均值：

| 对象 | 非零动作对 /121 | 涉及多动作根 /35 | 尺度 |
|---|---:|---:|---|
| 窗口后逐流Z增量 |69|22|逐flow绝对均值0.2264，最大1.0 packet-equivalent|
| 窗口后逐流Y增量 |32|9|逐Class A绝对均值0.1083，最大0.9833 period-equivalent|
| 最终正SLA超额差 |74|23|绝对均值2.0304pp，最大9.375pp|
| 最终平均SLA满足flow数差 |9|3|最大0.75个flow；9/121=7.438%|
| 最终availability超额差 |33|10|绝对均值1.7261pp，最大12.9925pp|

总Z汇总会隐藏流间再分配：逐流窗口后69对非零，汇总仅27对非零。
因此额外完成**flow-conditioned向量probe**，Class B Y真正mask，不以伪0参与。

最大excess效应集中于recovery竞争：tick130568的A0/B1与B0/B1为−9.375pp；
tick253448的B0/B1、B0/B2为+8.75pp。这是根动作对的差，不是新策略收益。

跨续策略的excess非零对84个，其中10个有相反优劣；availability 36个，其中4个相反。
sat非零对37个未见相反符号，但P1只有3根有最终sat变化，且候选顺序的majority已100%。
不能把该一致性当成可泛化学习证据。

CRN相对独立实现的配对差值方差和比率：Z0.4081、Y0.2547、excess0.6736。
降噪确实发生，但未消除未知未来与闭环续策略敏感性。P1仍有20个excess对在不同tape
上出现相反符号。

## 4. SLA边界与constraint redistribution

分析margin=epsilon−已报告M/N；N=0 unknown，near尺度取1/N，不调阈值。
Z表征反射后的历史超额债务；margin表征当前相对比例边界的位置，两者不重复。

精确反例：两个Class B，epsilon=.2，同deadline、只剩同一个可服务机会。
A历史N=5,M=5,Z=4，margin=−.8；B历史N=5,M=1,Z=.8，margin=0。
drift选A：value3.6 vs .72；期望成功服务两者同为.9；
平均正excess也更偏A，但sat目标选B：期望满足flow数.9 vs0。
因此不能要求一个线性VQ目标同时最大化所有threshold目标。

1452个配对实现中169个存在平均SLA边界跨越，共219个flow跨界；
363个“动作对×续策略”中67个至少一次跨界。BCE是action-dependent诊断量，
没有加入reward、VQ或actor。

原A5相对A1满足→违反：42为4个、7为3个flow实例，反向均0；相对rule为0/0、1/1。
这些边界迁移支持“资源再分配+目标几何冲突”的解释，不能唯一归因为错误过度偿债。
其中存在0/4→2/4的大幅变化，不能全部说成near-boundary轻微跨界。

本开发集Class A每flow只有8包，epsilon=.1使一包miss就不满足平均SLA。
在本批完整reset轨迹，平均SLA满足因此同时意味着零miss、零U；
联合Z/Y满足数与平均SLA满足数完全一致。**这是有限合同/样本结构，不是Y一般冗余。**

## 5. 可预测性：更小的差值不一定更容易预测

trace-family整组CV；重复tape取均值，反向动作对保持同fold并做数学反对称投影。
固定ridge alpha1和5NN，无搜索。公开特征含当前H/Z/Y/O及N/M导出的margin，
不含未来arrival/TB、剩余episode真值、DP最优动作或最终指标。

P1代表性ridge EV（共同H的undiscounted signed诊断成本，**不同于旧gamma=.9 MC label**）：

| 目标 | state V | action Q | pair difference |
|---|---:|---:|---:|
| 汇总Z long |.3867|.3867|−.3057|
| 汇总Y long |.1320|.2170|.5456|
| 汇总Z after-h |.2152|.2130|−.5234|
| 汇总Y after-h |−.0571|−.0510|.0238|
| 最终正SLA超额 |.7177|.7198|−.3171|

Y完整差值比absolute target更容易解释，但主要含O已表达的短期结构；
扣除短期后EV与排序明显下降。Z/excess并未出现“pair一定更可预测”的结果。
负EV不等于任何模型不可能，只代表本次固定probe的跨family泛化失败。

逐flow after-h probe：Z ridge/5NN EV=−.0074/.0661，符号47.26%/50.00%，
majority52.74%；Y EV=.0649/.0679，符号59.62%/48.08%，majority59.62%。
因此没有达到预登记“至少70%、且超majority10pp”的残差排序门槛。
pooled sat top1可高达97.14%，也受稀疏标签/平局影响，不可替代非零排序检验。

当前观测包含真实可预测结构，但不足以认定残差排序可学；
也未证明必须新增feature。六family与四tape不足以估计Bayes ceiling或区分所有模型能力。
本轮不新增正式状态，不修改目标或训练器。

## 6. Y/Z因果信用时钟

两类证据严格分开：

### 6.1 原stochastic训练标签的known-cohort potential

Z每seed44个正label，43个在更早/当前已知cohort模型下存在potential ancestor。
Y原112/80个正label，扩展到报告区间的已知cohort推演均能找到potential。
这比旧四机会24/16个potential batch的范围更长，并且排除了未知timer；
**不能据此宣称原30/22个训练batch全被当前actor实际控制**。
缺少每episode pre-update policy完整快照，原随机控制器的全部真实genealogy不可重建。

原标签potential最后控制→release，中位Z17544 ticks=.5711ms；
Y为52104/54024 ticks=1.6961/1.7586ms，P90 93960/106248 ticks。
首次potential Y间隔中位184584/230664 ticks=6.0086/7.5086ms。

### 6.2 真实冻结A5 seed7 eval的动作干预

103次同轨迹干预；原动作fork均完整复现原M/U/on-time。
44个被测试正Z报告区间，41个有真实action-sensitive祖先；
48个正Y区间，48个有更早action-sensitive祖先。
这些是**既有贪心评估**的计数，不能冒称原训练30/22个批次。

| release−control | mean | median | P90 | max |
|---|---:|---:|---:|---:|
| Z last，ticks |19229.85|17544|17544|136584|
| Y last，ticks |66824|61704|118536|136584|
| Z first，ticks |119632.59|26872|324744|447624|
| Y first，ticks |148744|123144|241416|259464|

Y last decision gap中位3.5，P90=7，max=8；gamma*lambda=.855对应中位保留质量
约.5797，最远.2856。Z last gap中位0，基本不受decision折扣衰减。
first/last是全部被测试多合法根中的边界，未包含H锁定的无选择窗口。

延迟信用是Y风险之一，尚不能证明是低EV的唯一或主要原因：
成本释放时无选择、未来TB、后续报告/动作耦合和开发样本差异同样存在。
没有将事后标签提前供actor使用。

## 7. O/G摊销诊断与复杂度

O approximator为固定5NN，输入292维当前因果特征，**X/U/delta/G全部删除**。
改变exact O数值不改变其输入，保留H/mask；预测X、U/T后代入原G公式。
从未控制G4、未产生正式checkpoint。180状态leave-one-family-out；
teacher464按232个几何组隔离，债务不同的同几何状态不能跨训练/测试fold。

| 检验集 | X MAE packet | U/T MAE | 全体tie-aware top1 | 非平凡G top1 | 非平凡差值sign |
|---|---:|---:|---:|---:|---:|
| 六development |.13035|.02622|97.222%|76.190%（21状态）|80.000%（50对）|
| teacher geometry CV |.05450|0|97.414%|91.724%（145状态）|90.966%（321对）|

不能使用97%全体一致率掩盖H锁定与平局。developer X误差和非平凡sign未过预登记门槛。
teacher为Class B合成几何，不能冒充mixed availability泛化。
teacher因果输入320种签名未发现同输入不同O标签的alias，未说明高精度近似已认证。

单query近似中位125.3us，fresh exact O中位196.9us（约1.57倍差异）；
前者不计H/feature构建，且5NN查询随训练样本数线性增长，不能证明可部署实时性。
旧4D扩展grid保持有效：4→8flow、depth4、2attempt中位11.11→52.73ms；
8flow depth6为313.35ms。当前proxy最多5flow，不能将其小状态速度外推8flow场景。

## 8. 路线决定、训练资格和创新表述

| 路线 | 已支持 | 未闭合 | 本轮决定 |
|---|---|---|---|
| C-R长期残差RL |非零闭环效应、边界结构、可控祖先|跨trace非零排序、SLA改善与安全、跨续策略一致性|不准入训练|
| C-O联合机会摊销 |确定性因果O、扩展成本、一定排名保持与小状态速度潜力|服务精度、非平凡冲突排名、规模/部署安全|选为下一主诊断方向；不准入policy训练|

后续只推进C-O的离线误差归因/压缩可行性，暂不实现残差actor。
若未来重启C-R，学习量必须是matched-state/action的**逐flow窗口后相对增量**，
而不是absolute总return，也不能把已被O解释的部分重复学习。
bounded correction只能保护某个既有G argmax；若SLA阈值目标本来与G目标相冲突，
该保护也会阻止修正。尚无安全的长期correction界。

监督O近似本身不是强化学习。本轮未证明RL不可替代，更未证明高性能新算法。
课题与三层框架保留；第二创新点保持研究表述：

> 面向6G-TSN混合流异构SLA，利用虚拟队列描述长期约束状态，结合deadline可达性
> 与联合服务机会构造结构化调度引导，并研究学习方法对联合机会及结构模型未覆盖的
> 可控长期增量的可扩展近似。当前机制验证已完成，增量学习与独立性能尚未认证。

新增22项诊断测试，fresh no-training检查176/176通过；历史693项回归凭证保留，
4D20+4E22后测试inventory735，**没有声称本轮全量735fresh执行**。
最终保护核查与G1～G7有效性见`artifacts/stage8c4e/review.json`；G8=false。

## 9. 可复核入口

- `research/stage8c4e/replay.py`：主成对CRN；
- `credit.py` / `credit_actual.py`：potential与真实评估祖先分开；
- `probes.py` / `vector_probe.py`：固定跨trace诊断，未训练policy；
- `rl_training/stage8c4e_probe.py`：诊断回归/5NN，numpy仅在非纯模型目录；
- `analyse.py` / `close.py`：单位分解、BCE、精确反例、CRN方差与runtime；
- `test_run.py`：显式无训练测试选择；`review.py`：证据封存与路由结论。

全部产物新增于`artifacts/stage8c4e/`；原4D/4/3C和G1～G7历史文件不覆盖。
