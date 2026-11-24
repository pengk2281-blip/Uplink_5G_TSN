
# Stage 8C-4N结果：结构引导学习、策略摊销与RL必要性


2026-10-06；课题《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。

**N1通过；N2注册预算完成；机制准入=No-Go；RL独立必要性=未通过；G8=false。**
S/R/adaptive RL历史No-Go保持；不创建V3，不进入8C-5。所有结果限既有development V2六配置/固定TB tapes/三policy seed。

六配置等权、三seed等权；availability按Class A正确计量。混合均值不代替逐配置/逐流验收。

|方法|OT|平均SLA excess|worst-flow miss|availability excess|SLA满足比例|逐seed/config观测NI|
|---|---:|---:|---:|---:|---:|---|
|B0 Teacher|64.4696%|27.0495%|51.4323%|2.1786%|33.3333%|reference|
|B1 Vanilla RL|64.6396%|30.6985%|70.2604%|9.3131%|51.5741%|未通过|
|B2 H-masked RL|64.7034%|33.2326%|72.5521%|8.5527%|50.0000%|未通过|
|B3F VQ feature-only RL|64.7169%|32.2925%|68.1250%|2.1992%|43.0556%|未通过|
|B3 VQ-guided RL|64.6911%|31.1862%|62.1962%|1.7798%|41.6667%|未通过|
|B4 Full guided RL|64.5891%|31.0399%|70.5035%|8.4538%|41.6667%|未通过|
|B5 Behavior Cloning|64.6865%|31.6866%|72.5521%|8.4993%|41.6667%|未通过|
|B6 On-policy distillation|64.6736%|32.0013%|72.2396%|8.5119%|43.0556%|未通过|

|方法|validation OT|validation SLA excess|validation worst-flow|validation availability excess|OT seed std|worst seed OT|
|---|---:|---:|---:|---:|---:|---:|
|B1|70.8411%|27.9369%|70.3819%|1.3313%|0.1620%|70.6547%|
|B2|70.9206%|31.1111%|72.8125%|0.3560%|0.0000%|70.9206%|
|B3F|70.8475%|29.4878%|68.6458%|0.3560%|0.0963%|70.7561%|
|B3|70.7561%|27.4262%|61.4410%|0.3560%|0.0988%|70.6739%|
|B4|70.7744%|26.7708%|68.8194%|0.3560%|0.0317%|70.7561%|
|B5|70.8749%|28.1684%|72.8125%|0.3560%|0.0571%|70.8109%|
|B6|70.8749%|28.8064%|72.2917%|0.3560%|0.0791%|70.7835%|

|配置|Teacher OT|B4 OT|BC OT|B6 OT|B4 mean SLA excess−teacher|B4 worst-flow−teacher|B4 availability excess−teacher|B4 seed配对NI上界|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|dev-normal|93.9583%|93.6458%|93.6458%|93.6458%|0.0000%|5.6250%|0.0000%|未通过|
|dev-joint|55.3750%|55.8958%|56.1042%|56.2500%|8.5677%|43.7500%|-0.1462%|未通过|
|dev-stress|25.7589%|25.6696%|25.7440%|25.5208%|0.0625%|0.0000%|40.0973%|未通过|
|dev-phase|92.7083%|93.0208%|93.0208%|93.0208%|0.0000%|5.9375%|0.0000%|未通过|
|dev-availability|44.9219%|45.2344%|45.2344%|45.2344%|8.8021%|26.5625%|-2.1536%|未通过|
|dev-recovery|74.0954%|74.0680%|74.3695%|74.3695%|6.5104%|32.5521%|-0.1462%|未通过|

继承4H已有容量证据，以下不是训练结果产生的新分类，也未据此改split或gate。四个配置平均SLA联合不可行；本轮做相对teacher NI，不能据此宣称可行区样本复杂度或全SLA保障。

|既有V2配置|无损无线OT容量上界|同时满足平均SLA所需OT|该必要容量条件|
|---|---:|---:|---|
|dev-normal|960|832|满足必要条件，非可行性充分证明|
|dev-phase|960|832|满足必要条件，非可行性充分证明|
|dev-joint|960|1344|不满足，平均SLA联合不可行|
|dev-availability|640|1088|不满足，平均SLA联合不可行|
|dev-recovery|960|1038|不满足，平均SLA联合不可行|
|dev-stress|640|1920|不满足，平均SLA联合不可行|


### 1. RL目标为何从性能增量调整为学习机制？

4系列尤其4M已关闭当前确定模型的稳定增量/adaptation准入。本轮独立检验结构能否减少学习错误和探索成本、将teacher决策摊销，以及回报是否提供纯模仿之外的价值；没有撤销旧No-Go。

### 2. Teacher具体结构是什么？

原异构Z/Y合同债务、公开deadline/重传/CQF可达性H、冻结四机会optimized exact O联合ΔX/ΔU，按Σ[ZΔX−YΔU/T²]选合法动作，EDF/ID tie。因果公开状态，无未来TB/arrival真值，不是全局DP oracle。

### 3. Student在线输入有哪些？

27维每候选物理/合同/H与有界Z、Y/T、Class A/time-safe/report状态特征，加27维候选均值池化。54→32→16→1共享网络，硬mask；没有exact O坐标、score或future/config ID。B1/B2分别删去H/VQ信息，B3F同信息仅feature。

### 4. Exact O是否只在训练使用？

Student部署调用0。O用于teacher训练数据、自身轨迹完成后的标签，以及评估轨迹完成后的离线结构审查；teacher参考部署仍计算O。因此“训练期privileged guidance”成立，需同时披露评估离线审查，不能说整个实验只训练阶段运行O。

### 5. H如何成为hard safety mask？

公开日历计算H_now/H_skip；最后成功机会tier0优先、重传保存tier1其次，再tier2。tier0/1禁idle，只允许对应tier；softmax前置−∞，网络无法覆盖。多个紧包冲突只能选保护集合内动作，不能保证同时保存全部包。

### 6. VQ怎样显式引导而非普通feature？

B3用异构Z/Y的明确排序标签产生CE梯度；B4用Z/Y×联合机会的teacher CE。B3F与B3/B4同student features/mask但没有引导loss，另有B2区分H作用。保守解析dominance mask计入结构，不将所有变化单独归于CE或VQ。

### 7. Guidance loss是什么？

仅加权action cross entropy w·(−logπ(aT))；关键/high-confidence权重1，free=.1。B4为PPO+λ/2·(自身标签CE+静态teacher CE)，λ固定线性1→.2，共六轮。B3无O；BC仅静态CE；B6有自身标签但无reward。固定环境reward和cost在报告后释放，G不充作reward。

### 8. Critical/free区域如何定义？

Critical=H最后/重传保存、唯一合法动作或解析区间strict dominance；High-confidence=其余teacher top gap>1/20；Free=其余near-tie。Critical mask永不anneal。teacher非唯一时允许合法不同选择；联合disagreement不是自动错误。

### 9. Vanilla RL表现？

六配置/三seed OT=64.6396%，SLA excess=30.6985%，worst-flow=70.2604%，availability excess=9.3131%。最终逐seed/config观测NI未通过；其余完整表见上。

### 10. H-masked RL表现？

六配置/三seed OT=64.7034%，SLA excess=33.2326%，worst-flow=72.5521%，availability excess=8.5527%。最终逐seed/config观测NI未通过；其余完整表见上。

### 11. VQ-guided RL表现？

六配置/三seed OT=64.6911%，SLA excess=31.1862%，worst-flow=62.1962%，availability excess=1.7798%。最终逐seed/config观测NI未通过；其余完整表见上。

### 12. Full guided RL表现？

六配置/三seed OT=64.5891%，SLA excess=31.0399%，worst-flow=70.5035%，availability excess=8.4538%。最终逐seed/config观测NI未通过；其余完整表见上。

### 13. Behavior Cloning表现？

六配置/三seed OT=64.6865%，SLA excess=31.6866%，worst-flow=72.5521%，availability excess=8.4993%。最终逐seed/config观测NI未通过；其余完整表见上。

### 14. 各方法sample efficiency？

包含teacher collection成本，初始、三轮、六轮只在注册检查点检查所有validation配置NI：

|方法|seed42|seed7|seed19|
|---|---:|---:|---:|
|B1|未达；右删失 15360|未达；右删失 15360|未达；右删失 15360|
|B2|未达；右删失 15360|未达；右删失 15360|未达；右删失 15360|
|B3F|未达；右删失 15360|未达；右删失 15360|未达；右删失 15360|
|B3|未达；右删失 15360|未达；右删失 15360|未达；右删失 15360|
|B4|未达；右删失 23040|未达；右删失 23040|未达；右删失 23040|
|B5|未达；右删失 7680|未达；右删失 7680|未达；右删失 7680|
|B6|未达；右删失 23040|未达；右删失 23040|未达；右删失 23040|

未达为右删失；重复同TB tape不是独立环境样本。BC无自身环境交互，其7680 teacher样本重复训练不记成新增N_env。

### 15. Learning curve AUC？

归一化注册更新预算的0/3/6 trapezoid；以下是validation曲线，lower-is-better指标保留其原方向。BC的N_env恒定，因此不能解释成BC环境步数AUC。

|方法|validation OT AUC mean±seed std|SLA excess AUC|worst-flow AUC|availability excess AUC|
|---|---:|---:|---:|---:|
|B1|70.7263% ± 0.0645%|25.6214%|70.6597%|2.0628%|
|B2|70.8556% ± 0.1126%|29.5566%|72.3438%|0.8437%|
|B3F|70.8703% ± 0.0277%|29.2122%|67.3872%|0.3560%|
|B3|70.8023% ± 0.0669%|28.2592%|64.1970%|0.3646%|
|B4|70.8384% ± 0.0237%|27.9861%|68.5156%|0.3560%|
|B5|70.9092% ± 0.0143%|30.3429%|72.8125%|0.3560%|
|B6|70.8543% ± 0.0599%|28.7185%|72.3351%|0.3560%|


### 16. Seed stability？

mean/std/worst seed按三policy seed、配置等权计算，上方validation表及analysis.seed_stability包含全部五指标和描述性95% t区间。三seed不能认证未知traffic的稳定性，0方差分母不记为改善。

### 17. Catastrophic regression？


|方法|相邻checkpoint回退次数|相对teacher严重退化的eval cell|训练严重退化episode|
|---|---:|---:|---:|
|B1|16|46|18|
|B2|7|53|11|
|B3F|6|53|11|
|B3|2|49|13|
|B4|3|54|13|
|B5|0|54|N/A|
|B6|0|54|13|

回退相对前一注册checkpoint；严重teacher差距单列，训练stochastic episode单列。无额外seed、重启选择或最好checkpoint替换。

### 18. 训练期间Z/Y债务？


|方法（三seed均值）|own training steps|teacher collection steps|Σt Z|Σt Y ticks|positive avg exploration cost|positive time cost ticks|
|---|---:|---:|---:|---:|---:|---:|
|B1|15,360.000|0.000|5,240,839.333|111,624,825,811.333|4,667.967|87,919,994.237|
|B2|15,360.000|0.000|4,588,713.400|88,396,452,320.011|4,104.833|69,819,650.027|
|B3F|15,360.000|0.000|4,588,070.733|87,751,358,128.944|4,104.100|69,353,863.080|
|B3|15,360.000|0.000|4,585,405.400|88,175,548,934.853|4,094.400|69,698,315.213|
|B4|15,360.000|7,680.000|4,583,793.067|82,220,735,369.019|4,079.233|65,305,111.843|
|B5|0.000|7,680.000|N/A（无自身探索）|N/A（无自身探索）|N/A（无自身探索）|N/A（无自身探索）|
|B6|15,360.000|7,680.000|4,594,911.800|84,774,360,280.592|4,089.233|67,083,543.075|

Z为packet债务、Y为ticks，分开累积，final/max/轨迹在各trajectory文件。BC没有自身探索，N/A不能写成BC的物理债务为0。

### 19. SLA exploration cost？

上表按实际released positive average/time channel核算；真实miss/U、mean training excess、availability、worst-flow、SLA满足比例保留在trajectory.metrics/探索原始字段。学习收益判定使用冻结25%门槛，没有按终点重新缩放或改reward。

### 20. Critical结构错误率？

最终checkpoint完整closed-loop评估：

|方法（三seed×六配置合计）|非空决策|H error|last-opportunity error|retry error|critical mask error|joint disagreement / joint states|high-regret error / 非空决策|teacher top-gap>1/20状态数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B1|15732|0|0|0|0|2856/3840|6657/15732|4328|
|B2|15732|0|0|0|0|3285/3840|7518/15732|3897|
|B3F|15732|0|0|0|0|3297/3840|5265/15732|5568|
|B3|15732|0|0|0|0|3246/3840|4699/15732|5964|
|B4|15732|0|0|0|0|3297/3840|7339/15732|6583|
|B5|15732|0|0|0|0|3235/3840|7415/15732|6602|
|B6|15732|0|0|0|0|3293/3840|7161/15732|6587|

探索期间的硬结构违规另列：

|方法（三seed全训练轨迹）|H error|last-opportunity error|retry preservation error|critical mask error|
|---|---:|---:|---:|---:|
|B1|3114|1483|1631|3114|
|B2|0|0|0|0|
|B3F|0|0|0|0|
|B3|0|0|0|0|
|B4|0|0|0|0|
|B5|N/A（无自身探索）|N/A（无自身探索）|N/A（无自身探索）|N/A（无自身探索）|
|B6|0|0|0|0|

高regret误选也可能发生在top两动作near-tie但选择了较差第三动作的状态，因此其分母使用全部非空决策，不能误用teacher top-gap状态数。训练轨迹H检查覆盖全探索；全O/regret审查覆盖注册checkpoint评估及B4/B6的自身标签轨迹，未宣称所有方法每个训练步都有O审查。
所有采用mask的方法H/last/retry/critical违规均应为0；联合机会或teacher disagreement本身不能判为违反结构。C1原合同/历史反例作为固定诊断另报：

|方法|三seed C1 teacher-disagreement|strict高regret error|平均fixed-teacher regret|H违规|
|---|---:|---:|---:|---:|
|B1|3/3|3/3|0.304380|0|
|B2|3/3|3/3|0.502380|0|
|B3F|3/3|3/3|0.502380|0|
|B3|3/3|3/3|0.304380|0|
|B4|3/3|3/3|0.370380|0|
|B5|2/3|2/3|0.202920|0|
|B6|3/3|3/3|0.304380|0|

C1不加入训练/validation；fixed continuation teacher不等于DP最优策略。注册helper最初沿用了当前B epsilon=.2、N=M=0，故benchmark.core_C1只是原timing/Z几何，不是原历史的完整复现。最终发现此fixture身份错误，保留该结果，并在C1_original_contract_check恢复legacy epsilon=.1、原可实现历史和N/M；上表使用修正核对。policy更新0，业务场景/准入判据未改，明确标posthoc工程修正。

### 21. RL是否比BC减少closed-loop compounding error？

注册Closed-loop Benefit 未通过。必须同时对B5和reward-free B6过门槛，排除仅on-policy标签优势；自然shift、三时段错误、debt drift均在analysis和benchmark.openloop保留。TV变化本身不是compounding error的证明。

|对照/validation配置|RL减少SLA excess（三seed均值）|自然shift/债务/错误修复（三seed）|注册closed-loop门槛|
|---|---:|---|---|
|B5/dev-phase|0.0000%|[False, False, False]|未通过|
|B5/dev-availability|0.0000%|[False, False, False]|未通过|
|B5/dev-recovery|4.1927%|[False, False, False]|未通过|
|B6/dev-phase|0.0000%|[False, False, False]|未通过|
|B6/dev-availability|0.0000%|[False, False, False]|未通过|
|B6/dev-recovery|6.1068%|[False, False, False]|未通过|


### 22. Cross-configuration generalization？

完整normal/joint/stress训练，phase/availability/recovery验证，未随机拆窗口。上方validation表与逐配置表是实际跨配置结果；不是held-out认证。是否改善必须结合worst-flow和availability，不能以mean OT代替。

### 23. Student能否不依赖exact O在线推理？

已验证可以：policy数值接口无O，select不实例化O，每个evaluation online O调用0；离线审查和teacher标签隔离。其代价与性能是否合格是另一个必须通过的问题。

### 24. Student与teacher推理成本？


|controller|matched teacher mean ms|student mean ms|mean speedup（均值之比）|逐配置/seed最小P95 speedup|deployment NI|Amortization|
|---|---:|---:|---:|---:|---|---|
|B4|0.8027|1.0418|0.770|0.776|未通过|未通过|
|B5|0.8027|1.0261|0.782|0.781|未通过|未通过|
|B6|0.8027|1.0248|0.783|0.770|未通过|未通过|

单CPU单线程，同公开状态、相同实测observer提取成本，包含H/dominance/features/tensors/forward/greedy。实时RAN部署未认证。
|controller|参数量|double参数bytes|Python每调用peak bytes|
|---|---:|---:|---:|
|teacher|0|0|18392|
|B4|2305|18440|21895|
|B5|2305|18440|21895|

Python peak与参数bytes分别报告，不是完整torch native/device/process内存。

### 25. Student相对teacher是否满足NI？

B4逐seed/config观测NI=未通过；每配置seed配对上95%界NI=未通过。注册margin：OT 1pp、SLA excess .5pp、worst-flow 1pp、availability .01pp、SLA满足比例0。全部42方法/config检验原值在analysis.non_inferiority，未事后改margin。

### 26. VQ guidance是否带来Learning Benefit？

冻结综合Learning Benefit=未通过。相对B1/B2/B3F过程比较如下；B3及B3F另列，不将结构联合效果单独归于Z特征。

|对照|三个seed OT AUC差(pp)|positive average cost减少比例|OT std减少比例|总样本减少比例|过程门槛|
|---|---|---|---:|---|---|
|B1|0.092%, 0.166%, 0.078%|12.981%, 12.684%, 12.168%|80.4625%|N/A, N/A, N/A|通过|
|B2|-0.096%, -0.096%, 0.140%|0.405%, 0.942%, 0.524%|N/A|N/A, N/A, N/A|未通过|
|B3F|-0.075%, -0.041%, 0.021%|0.339%, 0.954%, 0.524%|67.1202%|N/A, N/A, N/A|通过|

### 27. Amortization Benefit是否存在？

B4=未通过, B5=未通过, B6=未通过。O-free只证明消除了计算依赖；必须同时满足成本speedup和逐配置NI。BC即使满足也只能说明监督摊销足够，不能证明RL必要。

### 28. Closed-loop Benefit是否存在？

未通过。采用冻结双监督对照门槛；第21项给出逐config/seed差距和自然shift/debt/error条件。

### 29. RL相对监督学习是否有独立必要性？

未通过。本轮不能将网络学到teacher、on-policy标注或H mask收益包装成RL独有价值；不再启动新的RL角色搜索。

### 30. 是否进入Stage 8C-5？

否。本轮是有限学习机制审查，未授予8C-5准入，旧增量No-Go不撤销。

### 31. 是否创建V3？

否。只重用既有development V2，不改变其生成配置、旧结果或认证集。

### 32. 第二创新点如何表述？

可表述为：“针对6G-TSN混合流异构SLA与反馈—重传—CQF联合机会耦合，利用虚拟队列、deadline可达性和联合服务机会构造可审计结构化调度引导，并分析其适用边界。”不能声称稳定击败所有结构/统计规则或RL显著提升。

### 33. 第三创新点能否形成？

不能写成已经成功的“RL降低样本复杂度、闭环摊销并改善泛化”成果。可以写结构引导学习、监督对照、计算摊销和RL必要性边界分析的系统证据，明确正/负结果。

### 34. 当前题目是否仍有充分证据支撑？

作为研究过程题目可以保留，但“强化学习”作为已成立的核心方法/性能创新关键词证据不足。应正式评估去除该核心关键词；候选题目为《面向6G-TSN混合流的虚拟队列与联合服务机会结构化调度研究》。这是命名建议，未改既定课题文件或历史记录。

### 35. G8为何状态？

继续false。N1实施准入、完整预算和负结果证据闭合均不等于创新验收。G1～G7继承原凭证并复核受保护哈希；无held-out语义访问、无V3、无8C-5。


## 凭证和限制

entry/N1_review：训练前设计与历史保护；teacher_data及manifest：共享数据；各方法seed目录：三checkpoint、六update、完整evaluation；benchmark/analysis：成本和冻结判据；N1/N2 tests、review、evidence_manifest：独立检查与封存。
B6不是完整DAgger复现；B4的λ退火相对无PPO监督loss的缩放并非完全相同，因此即使出现正差也需谨慎归因。本轮负结果不证明所有可选architecture/loss/RL均不可能，但按照预设失败边界不再搜索。
固定teacher tapes和同tape重复限制样本复杂度及外部分布结论。三个policy seeds只作开发机制观察；teacher agreement、TV、训练mean变化均须结合系统多指标。内存未测完整native allocator，时延不认证RAN实时条件。
封存首次回归在64+31个结构测试通过后，四个旧内核模块因本轮工具直接导入torch/numpy而被迁移依赖边界挡在setUpClass。原失败日志保留在engineering_import_repair/N2_tests_initial_failure.json；随后将库访问置于rl_training运行时接口，保留原源码snapshot，AST/文本审计确认执行代码只改import，common仅增加修复凭证核查。训练权重、数值证据、loss/H/O/features/配置/预算/margin不变；receipt记录原/修复sha和准备规则恢复。重新运行受影响检查后才封存。
