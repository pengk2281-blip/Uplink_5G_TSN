# 结构压缩与RL增量解释的边界

2026-10-07；有限development普查，未进行policy更新。

## 压缩的三种含义不能混用

六teacher轨迹共15,360个UL，非空5,244个；raw/H/dominance/G reasonable动作槽位分别为26,045/20,801/20,801/16,545。H实际硬mask减少20.1344%的raw slots；保守dominance在这六配置没有额外删除。G用1/20 near-tie阈值定义teacher“合理候选”，联合减少36.4753% raw slots，六配置均达到预定义25%的描述性压缩门槛。

**H是真正执行的硬约束，G是有限权重CE先验。** Student仍可以在H集合内选取teacher reasonable集合外的动作。36.4753%不能称student实际硬动作空间缩小相同比例，更不能称性能收益、学习样本缩减或RL专属价值。

多H候选窗口2,773个，G reasonable多候选窗口1,175个；后者/全UL=7.6497%，与既有4H DFR一致。非空窗口中22.4066%仍有多reasonable候选；H多候选中42.373%仍有多reasonable候选。Near-tie不是长期有效学习窗口，不能替代4I/J的ELR界或严格FNT条件。

## Critical标签的覆盖限制

沿用4N定义，唯一动作（包括空队列idle）、H最后机会/重传保护或strict dominance都标critical。本轮六轨迹全部15,360窗口被该定义标critical；其中10,116个是空队列，5,244个非空。High-confidence和free标签均0；但protected集合内部仍有1,175个G near-tie多动作窗口。

因此“critical标签覆盖全体”不意味着全部窗口存在deadline紧急packet，更不意味着H唯一确定每个非空动作。该标签定义使near-tie的teacher CE也保持较强权重，是冻结学习协议的限制；未用新loss或annealing实验识别其因果影响，不能把负结果全部归因于有效自由度低，也不据此重开调参。

## Entropy与错误的归因

同teacher公开状态上、等配置/seed的平均action entropy：Vanilla RL=0.67865，B3=0.57665，B4=0.52459，BC=0.49630 nats。BC同样受hard mask，且entropy更低；低entropy不等于正确策略。各方法greedy H错误均0，但Vanilla RL仍给H禁止动作非零概率（全部三seed累计概率质量373.60665）；greedy回放零错误不能证明探索安全。

4N真实训练中Vanilla RL有3,114个H违规，hard-mask对照均0。这能支持硬结构防护机制；不能归因于VQ特征、VQ CE或RL回报独有贡献。Teacher joint disagreement和teacher regret单列，teacher不是全局最优oracle。

## 债务响应与规则自适应

12对自然局部相同、公开全局债务不同的状态中，冻结teacher动作改变5/12；同一F无需重设计。B4动作变化次数在seed42/7/19分别为1/0/1；B1、B3、BC均0/0/0。这里衡量policy sensitivity，不证明改变后的动作正确，也不证明teacher switch是最优行为。

## 复杂度与尚未认证的区域

规则的冻结source AST分支计数：optimized绑定1、exact实现45、含observer/simulator诊断包装的runtime50，总96；该计数包含非核心代码，只度量固定源码条件规模。随flow数改变没有新增规则分支或系数搜索。另有5个固定O预算常量（depth、max candidates、max active packets、max H windows、max nodes），物理/合同参数是双方共享输入，不能把它们当逐场景人工规则参数。

规模扫描2→8流teacher平均在线时延增长3.9267倍，确有计算增长；但student也增长且所有21个B4配置×seed性能NI失败。网络固定2,305参数、27+27特征、9个pack槽位，在这一范围能运行不等于规模优势；超过8候选未测也不受当前接口支持。

资源保持固定，所以flow数量增加同时增加负载；复制模板TB存在相关性。没有分离纯规模因果效应，不能外推大规模独立无线环境，也不能把固定小网络失败写为所有RL不可能。

公开状态是否充分Markov、teacher四机会近似之外是否存在更好的长期统一策略、不同表示/训练预算是否能学习这些行为，仍是未证明信息。按照本轮最后审查边界，未知事项不再转化为新的RL搜索路线。
