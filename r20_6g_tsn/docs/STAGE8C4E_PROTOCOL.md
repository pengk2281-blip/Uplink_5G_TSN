# Stage 8C-4E预登记：可控长期增量与因果信用

题目不变；G1～G7=true，G8=false。算法、VQ、H、O、报告/FLUSH、所有旧
训练产物逐字节冻结。不访问认证集，不更新policy/critic，不增加训练seed或episode。
此协议先于本轮标签、预测验证和统计结果冻结。

## 1. 范围、控制和随机性

主根状态固定为六development trace的Z+H+O规则轨迹中35个多合法动作窗口。
不按结果筛选根状态。根之前完整重放已发生的动作与TB结果并验证公开observer/context
相同；根时枚举所有H合法动作。根之后分别使用：P1冻结Z+H+O规则，P2冻结A1 seed42，
P3同H四机会有限已知cohort精确drift-DP（只看当前公开信息，非全episode oracle）。
P3只是一项小规模续策略敏感性参考，不加入部署actor。

四份**离线诊断噪声tape**：原executor trace，以及固定SHA256键
`8C4E-v1|trace|replicate|packet|attempt`生成的三份未来iid p=0.1补全。
已发生TB尝试保持原结果；所有根动作/续策略共享同一份未来tape。未来arrival同原trace。
它们是离线标签Monte Carlo积分，不是新增RL seed/episode，不用于性能认证、挑seed
或policy选择。四样本只能给探索性均值/符号稳定性，不能认证真实长期期望或统计显著性。
未来arrival/TB只进入G4 executor和事后标签，不进入actor/probe输入。

## 2. 单位与时间范围

每trace诊断共同截止H为最后packet deadline向上取整到receiver cycle。
真实FLUSH继续完整执行；H内availability积分单独统计，不能替换正式FLUSH指标。
短窗口h=min(四机会参考终点,H)，t为根动作。每flow分别保留：

- Z signed increment：在(t,h]或(t,H]到期的M−epsilon N，单位packet-equivalent；
- Y signed increment：(U−eta duration)/T，单位period-equivalent，仅Class A；
- on-time服务、正SLA超额、满足flow数、availability超额分别统计。

O提供的Q^O_Z来自已生成、非pending、该窗口到期cohort的精确H-EDF期望cost；
Q^O_Y来自其安全timer坐标。pending/不安全time不以0冒充真实量。
与完整闭环结果比较时，严格分解成：

`Delta_long − Delta_O = Delta_after_h + (Delta_actual_before_h − Delta_O)`。

左侧不是纯粹的“窗口后残差”：还包含未来arrival/pending、续策略差异、短期抽样差异。
只把Delta_after_h称为本实验的窗口后闭环增量。扣除项单位必须一致。
非线性excess/satisfaction不能直接减X/U。它们另用h时真实前缀目标与H终目标差值，
同时报告目标几何效应；不将其混称为Z/Y漂移的剩余量。

## 3. SLA边界与反事实

公开margin=epsilon−M/N。N=0为unknown；一个packet改变比率的幅度1/N作为near边界尺度。
safe: margin>1/N；near: |margin|<=1/N；violating: −2/N<=margin<−1/N；
severe: margin<−2/N。类别仅诊断，不进入policy、不按结果改阈值。
BCE记录配对动作造成的平均SLA满足→违反与违反→满足flow数量，time单独报告。

## 4. 离线预测检验

所有重复tape/动作/同根一律按trace family分组；leave-one-family-out，禁止随机行拆分。
固定5NN是非参数诊断probe，另固定ridge(alpha=1)作为线性对照，无参数搜索。
比较state→绝对目标、state+action→目标、state+action pair→差值；vector channel独立。
报告EV、符号准确率、非零标签majority基线、rank/top1、regret-weighted accuracy。
小样本/六family结果是可学习性探索，不是Bayes ceiling或新critic认证。

O压缩probe输入只使用当前公开packet/flow/H/calendar/pending合同特征，**删除X/U/G**。
固定5NN，目标为每action/flow的X及U/T。开发180状态及464teacher允许用于诊断；
teacher不同债务权重但相同几何状态必须归到同组，不能把重复几何分开冒充泛化。
开发跨trace与teacher跨geometry分别报告；不把teacher差异数据域混成一个高准确率。
部署仍使用exact O，此probe不得控制G4，不保存正式checkpoint。

## 5. 因果信用范围

原30/22 positive-Y batch、41/44 Z敏感性结论不回溯修改。
对原训练日志根状态可做已知cohort exact期待值ancestor审计；它是当前可观测模型下的
potential ancestor，不等于证明原随机轨迹的真实原因。4E主反事实额外逐测量interval统计
实际U和deadline结果，通过配对续策略建立**指定续策略下**的causal ancestor。
不将新确定性闭环的报告批次冒称原stochastic训练批次。
分别记录measurement end与report release到first/last可控动作的tick/decision距离，
与gamma=.9、GAE lambda=.95的每decision衰减比较。

## 6. 路线筛选（不因结果改动）

C-R研究准入：重要非零窗口后残差，有跨续策略一致性；跨trace非零符号准确率至少0.70，
高于majority基线至少0.10；具备最终SLA改善与总体安全证据；bounded correction有依据。
C-O研究准入：exact扩展成本成立；跨trace与跨geometry action top1(允许真实tie)至少0.95，
非平凡差值的符号准确率至少0.90；MAE X<=0.05packet、U/T<=0.05；单state推理快于exact。
这些只决定下一研究方向，不自动授权正式policy训练或G8通过。
两路线都不足则明确No-Go，仍必须选证据较强的一条作为下一**诊断**方向，不强行开训。

不添加reward、VQ、特征、actor或guidance；不访问held-out，不进行正式性能结论。
