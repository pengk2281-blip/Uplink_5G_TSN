# 阶段8：R222影子网关机制迁移核查预定义

只做现有checkpoint/83正式场景的冻结策略回放、三种影子候选信号和有限反事实，不训练、不修改环境/动作/基础reward/历史凭证，不开G8。预先登记config及本合同，再执行。

## 来源核查及术语

先读R222 `_VirtualGateway` / `_install_shaping`，实际旧reward函数、r175训练builder、R221/R222/R224日志与R223推导。旧checkpoint按引用路径及workspace检索核查；没有找到不得假称完成原模型重放。旧step聚合解码结果的可见时钟不能默认为当前ACK时钟。

历史Z为代理违约缺口 `[Z+M−.1N]^+`；shadow gateway为已知无线动作/确认驱动的下游状态推演。后者不自动构成Lyapunov约束债务。新称shadow gateway / cross-domain risk，不将所有预测变量混称VQ。

## 信息合同

沿用比本轮概述更具体的冻结G1/G6合同：真实CQF occupancy/delivery不向actor公布。新publisher仅复用local_snapshot生成过的本地packet、当前Context、公开配置、已经发出的本地TX记录、已经返回ACK/NACK。未知背景、未来arrival/outcome/event堆、实际下游状态全部不进入预测。真实结果仅在回放结束后作离线核对。

保留完整31维PPO和相同action mask。副本只保存预测账本，不修改kernel。horizon取当前已知packet的最大deadline及本动作候选完成时刻，不读未来episode长度。

## 三候选信号

S1：对已报告ACK成功作业，以公开时延重构entry，按原strict boundary/gate/buffer/link容量推演drop或deadline loss。当前尚未反馈的尝试（含本动作）只作为可选success branch，输出lower/upper；lower不含尚未知TB成功的报文。upper是条件风险上界而非确定会发生的drop。不存在对未来scheduler动作的假定。

S2：当前已知、可推导准备状态的报文，比较动作前后单报文可达集合；未选报文跳过本机会，所选报文分别考察本次成功/本次失败后准备完的分支。输出新增无路径报文lower/upper，并单列 `H_now=2→H_skip<2` 的重传余量损失。不能把它冒称独立于现有H的新增信息。

S3：同一CQF批次内已知作业/可选success作业的超额需求（packet及bit），分别给lower/upper。对所有ready报文同时假定当前发送会违反单TB容量，禁止这种制造影子拥塞的方法。

S1/S3使用过去已执行的TX和当前一个合法动作，不把候选批次当作同时发送，也不分配未来UL资源。S2只检查机会存在性，不承诺未来资源会被预留。

## 两层回放，不能混淆

1. 固定actor原动作：计算原真实reward、冻结C式Z pressure、同proxy标签的EWMA/累计pressure、已报告S1损失增量、当前S2及reserve代价，生成八组反事实reward序列。不更新网络；序列差异不等于学习增益。
2. 当前合法动作的未训练字典序cost探针：history分数/影子风险/guard分别排序，原PPO概率仅作tie-break，另保存guard-only、S2-only、S3-only控制。这不是新PPO动作概率或新reward训练策略。记录S1为零时shadow preference必须等于原PPO，组合变化必须与guard-only比较归因。

单位计数系数1只作诊断坐标，不扫描λ；有限窗口预测与实际reward为不同对象，不能用选定动作的真实reward填给未选动作。若真实分支验证需要未来trace，只在单列离线分支评估器使用，不回流动作代价。

## 反例与门槛

预登记：同历史不同CQF相位、同历史不同feedback/retry预算、同历史不同deadline、同shadow不同公平历史、未知CQF背景不可辨识；另用两个同批ACK作业核对CQF数学和实际服务，明确该拥塞输入不能由冻结单TB日历自然产生。

先检查是否存在结构性零信号：固定转送、单TB、UL间隔远大于CQF周期。不能为了得到非零信号增加CQF压力、用oracle背景或把gateway-only反例给UL策略看。

正式训练建议必须同时有因果性、与history可解释区分、正式trace动作分离、真实跨域风险对齐、多seed支持、尺度可控、G1～G7保护通过；若S1/S3无正式决策信号，即使S2/guard改变动作也不算shadow gateway独立机制成立。G8本轮保持false。
