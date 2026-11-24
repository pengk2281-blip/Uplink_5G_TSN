# Stage 8C-4M结果：模型不确定性与非平稳适应审查

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》

**Adaptive RL admission = No-Go；RL-E4；AG/RAG/注册结构参考AH=0；ALR=0。**
225次预登记完整FLUSH后，C0/C1/C2W/C2E逐配对动作与终点完全一致。
停止当前模型范围内继续寻找RL核心性能增量；不建V3、不进8C-5、不训练policy；G8=false。
这不是所有非平稳调度或所有RL的普遍不可能性证明。

## 数据解释

主协议/grid/CRN/简单估计器先于主回放冻结。名义p=0.1等价性sanity是实现检查，不用于选择regime。
原G4协议、H/O源码、Z/Y、业务合同、历史结果及checkpoint不改；本轮另设条件独立分段p诊断wrapper。
C1只有当前p，不知道未来切换，是同结构参考，不是全局最优oracle。
AH只表示此结构参考相对登记简单方法的剩余空间。
下表等权平均45个配置/CRN；availability仅平均21个含A回放，无A的24个不填0。
不能凭混合均值宣称全SLA保证。

|控制器|OT|SLA excess|SLA满足比例|worst-flow miss|availability excess|
|---|---:|---:|---:|---:|---:|
|C0|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|C1|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|C2W|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|C2E|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|H|86.9273%|15.7509%|55.7407%|69.3322%|0.0539%|

各配置三CRN均值如下；同一行适用于C0/C1/C2W/C2E，逐CRN也相同。

|配置（三CRN均值）|OT|SLA excess|SLA满足比例|worst-flow miss|availability excess|
|---|---:|---:|---:|---:|---:|
|A1B1-aligned0-continuous-nominal|92.8819%|0.0000%|100.0000%|12.0833%|0.0000%|
|A1B1-aligned0-continuous-low-high-low|92.7083%|0.0000%|50.0000%|12.2917%|0.2634%|
|A1B1-aligned0-continuous-high-low-high|88.6111%|0.0000%|50.0000%|17.6042%|0.2960%|
|A0B3-aligned0-480-nominal|83.6765%|8.0556%|66.6667%|44.1667%|N/A|
|A0B3-aligned0-480-low-high-low|84.3627%|7.2222%|66.6667%|41.6667%|N/A|
|A0B3-aligned0-480-high-low-high|80.9314%|8.0556%|66.6667%|44.1667%|N/A|
|A0B3-class-separated-640-nominal|80.1852%|6.8056%|66.6667%|40.4167%|N/A|
|A0B3-class-separated-640-low-high-low|79.9074%|7.7778%|66.6667%|43.3333%|N/A|
|A0B3-class-separated-640-high-low-high|75.8333%|8.4375%|0.0000%|41.2500%|N/A|
|A1B3-class-separated-480-nominal|91.6667%|5.0000%|75.0000%|40.0000%|0.0000%|
|A1B3-class-separated-480-low-high-low|91.0859%|5.0000%|66.6667%|40.0000%|0.0390%|
|A1B3-class-separated-480-high-low-high|88.4848%|7.2917%|58.3333%|49.1667%|0.0780%|
|A1B3-class-separated-continuous-traffic-load|95.4248%|0.0000%|100.0000%|13.1635%|0.0000%|
|A0B3-aligned0-continuous-traffic-session|90.8854%|0.0000%|100.0000%|11.6991%|N/A|
|A0B3-aligned0-continuous-traffic-phase|85.8681%|0.0000%|100.0000%|14.4792%|N/A|

## 29项回答

### 1. 哪些非平稳因素有合法依据？

无线运行条件变化、任务进入退出、业务生成相位重对齐有物理/业务解释。标准移动性/传播变化与在线调度论文只支持背景，不为本轮概率和切换时间背书。详见信息与来源审查。

### 2. 纳入哪些变化？

U1共同标量TB概率；U2混合流活跃集；U3有限会话；U4生成相位。U5报告抖动不纳入，125μs不改。未新增逐流未知信道、相关失败、动态CQF或随机资源协议。

### 3. regime如何定义？

四个既有业务父配置各三模式：0.1稳定、0.05→0.20→0.05、0.20→0.05→0.20。1280ms，在H/3和2H/3切换。另有三个traffic-only控制。15配置×3CRN×5控制器=225完整FLUSH；清单先于主回放冻结。控制器不知未来切换。

### 4. Fixed structured性能如何？

C0五指标均值依次为：86.8342%, 4.2431%, 68.8889%, 31.0325%, 0.0966%。C0为冻结B4 Z/Y+H+O，不声称在所有指标上是最佳静态控制；4L margin+H证据保留。各配置/各tape结果见下表和原始runs。

### 5. Oracle regime-aware性能如何？

C1在45/45配对终点上五指标均等于C0。C1只知道当前p，是同结构参考，不是全局最优DP oracle；不知未来p/TB/业务。

### 6. Simple causal adaptive性能如何？

C2W（64 released反馈、Beta(1,9)先验）和C2E（1/16 EWMA）均逐配对等于C0。不搜索窗口/alpha，不按真实切换reset。统计估计不是VQ。

### 7. AG是多少？

五终点AG全部精确0；C0/C1的115,200个对齐UL动作差异为0。这里0是已回放样本结果，不是无限时域鲁棒性定理或所有分布统计认证。

### 8. RAG是多少？

C1相对C2W、C2E五终点均精确0。不是估计器额外改善了性能，而是模型知识在已观察控制中没有边际动作价值。

### 9. 哪些场景是ALR？

0/15。没有配置达到stable AG，更没有相对两个简单adaptive都有剩余gap。

### 10. ALR是否跨regime重复？

没有ALR，不能把多个No-Go当成跨regime正证据。

### 11. history有额外信息吗？

24个非静态channel回放：constant0.1的p MAE=0.075000，window=0.035630，EWMA=0.046482；nearest-regime分类为0.0000%/68.1543%/71.0645%。反馈历史包含统计信息，但没有调度增量。constant不是完整instant state。另做整trace/父配置/模式留出的固定ridge解释性probe，未改变准入。

### 12. VQ自身是否提供隐式适应？

Z/Y随released违约变化并影响flow排序。相对无VQ H对照，等权worst-flow改善38.2997pp、average excess改善11.5079pp、SLA满足改善13.1481pp；OT效应-0.0930pp、availability excess效应-0.0428pp（负号为变差）。该对照去除整套债务条件化O引导，测得的是联合引导作用，不能把差异独立归于Z或Y。它支持本轮约束再分配，不证明全面优越或新RL贡献。

### 13. VQ adaptation lag是多少？

定义为切换后first released正债务增量。48窗口中，窗口内flow平均Z lag的mean/median=35.466/14.125ms；Y只有7窗口发生增长，mean/median=131.155/72.584ms。不是首次发现regime所需时间，不把无增长/N/A当0。记录债务在切换前已存在。

### 14. debt overshoot是多少？

到下一切换前，相对last-known debt的最大新增量：每窗口最大flow Z均值4.2729、最大17.0000 packet-debt；含A的24窗口Y均值23735.3113、最大171697.8400 ticks。单位不同不相加。四种结构控制轨迹一致，没有估计器/RL缓解贡献。

### 15. recovery time是多少？

p估计恢复（误差≤0.03连续8决策且有新released反馈）：window mean/median/P90=88.167/76.131/128.346ms；EWMA=30.634/27.584/56.346ms。C0固定0.1不满足该估计条件，全部右删失。相对C1的SLA gap从未出现，不能说C0要224ms才适应；协议3个64ms bin确认均值224ms只是检测/对齐等待。该相对恢复不证明新稳态SLA可行。

### 16. 不同regime需要不同tradeoff吗？

没有此证据。16,563个多动作窗口中，9,503个p不同、7,928个G数值变化，pairwise排序符号变化0。全部多动作窗口中7,588个可由正比例（含恒等比例1）对应，其余有保序但非比例/全0；这个计数不等于发生数值变化的子集。不能把这观察写成所有state的共同缩放定理。

### 17. fixed coefficient无法覆盖全部regime吗？

未发现无法覆盖的证据，也未证明一个固定系数对全部潜在环境全局最优。固定guidance已达到current-regime-aware的45个终点，不具备系数搜索准入。

### 18. 是否存在Regime Tradeoff Conflict？

未识别。AG/AH门槛未通过，未事后扫描alpha制造冲突。alpha*最优性为未测/N/A，不写成已证明不可能。

### 19. simple contextual rule解决多少？

两种只调belief p的简单因果结构控制均达到C1，注册RAG=0。因为原始AG=0，不计算关闭gap百分比这种0/0指标，不另造contextual priority。

### 20. Adaptive Headroom是多少？

相对已登记C2W/C2E的C1参考AH=0。它不是全策略oracle-adaptive上界，不证明任何潜在learner的数学收益上限为0。

### 21. adaptive目标是否可预测？

没有合格action/coordination差异标签，因此未启动最优系数/动作目标模型。已做probe只预测当前p，不能把p预测当成action value可学习证据。

### 22. cross-regime generalization如何？

简单估计器不训练，直接用于全网格。解释性ridge按整父配置与整变化模式留出，所有split trace-disjoint；无时钟或regime ID特征。history降低p MAE，但留出变化模式分类约31.4%/32.1%，不能认证复杂belief learner。结果是事后诊断。

### 23. E1/E2/E3还是E4？

E4：No admissible adaptive role。E1无动态协调系数收益证据；E2无历史带来的可控价值差异；E3无偏离结构策略的重复收益窗口。

### 24. 是否仍VQ-guided而非end-to-end？

本轮没有新RL。如果未来独立研究，仍需H硬安全边界、Z/Y业务债务、O结构输入，learner只调已证明有价值的自由度；目前不能包装成已经成立的新算法。

### 25. 是否允许V3？

否。本轮15配置是bounded4M诊断网格，不是V3，没有改V2或认证集。

### 26. 是否进入8C-5？

否。停止当前模型范围内继续寻找RL核心性能增量，不接着换E1/E2/E3、新actor/critic或新随机环境续试。其他物理不确定模型只能列独立future work。

### 27. 第二创新点最终怎样表述？

“面向6G-TSN混合流异构SLA，以虚拟队列表征平均deadline与time-availability长期债务，结合重传余量感知可达性和联合服务机会构建可审计结构化调度引导，并系统研究其强化学习接入与增量价值边界。”不写RL显著提升、VQ稳定击败所有统计或成功自适应RL。既定题目保持，摘要结论必须公开RL开发No-Go；题目描述研究方向不替代性能证据。

### 28. 第三创新点能写自适应RL＋适用边界吗？

可写“时序、联合机会、异构约束及学习适用边界分析”，含非平稳适应价值的负结果检验；不能写已经提出成功自适应RL。关键边界是：历史可估计统计，而注册结构决策排序不受其变化影响。不是所有无线非平稳模型的定理。

### 29. G8为何状态？

继续false。负结果闭合与停止决策不等于创新性能验收通过。G1～G7由review独立复核。30新增测试，446项非训练回归新鲜运行通过；库存1005未全部新鲜执行，避免禁止的policy更新测试。

## 复现和边界

freeze→run→analyze→structure_audit→history_probe→test_run→report→review。
uniform按配置/CRN/packet/attempt固定，在TX_START锁定，在DECODE一次消费；
不在生成/解码时重新取regime。C0/C2无未来trace/regime能力，125μs报告与FLUSH沿用。
如果动作改变TX所属regime，同uniform可产生不同结果，这是合法物理交互。
JSON Fraction反序列化、测试event字段错误在报告前修正，执行器/主协议/配置/门槛未变。
History ridge为事后诊断，未改准入，不控制G4、不保存policy checkpoint。
限定共同标量p分段条件iid和可见业务切换；未覆盖逐流异构信道、相关失败、动态资源、随机报告协议。
原G1～G7有效不自动认证新增非iid随机分布；只审计旧凭证与协议保护。
