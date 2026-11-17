# 当前迁移文档与唯一执行主线

更新日期：2026-10-01（G5定义修订轮）。沿用八阶段；仅G5由显式[修订决定](G5_ACCEPTANCE_REVISION.md)补充为G5-PAPER-v2。当前G1～G5=true，G5-v2通过受最新[G5凭证](../artifacts/stage5/G5_review.json)校验约束；作者fidelity仍未认证，本轮不进入阶段6。第5–7节的226/207测试及G5=false为此前历史记录，第8节为当前入口。

## 1. 文档分工与优先级

| 文档 | 角色 | 本次执行规则 |
|---|---|---|
| [迁移可行性评估与执行方案](R16到Rel20_迁移可行性评估与执行方案_20260930.md) | 当前总方案及对旧判断的复核 | 范围、事实边界和进入条件的首要依据 |
| [分阶段执行计划](R16到Rel20_分阶段执行计划_20260930.md) | 实施顺序、产物与G1～G8验收要求 | 不另设迁移流程，不跳阶段 |
| [逐项迁移映射表](R16到Rel20_逐项迁移映射表_20260930.md) | 35项代码/模型的实施定位 | 当前编号记为MAP20260930_Mxx，防止与旧15项清单混淆 |
| [参数缺口清单](R20建模参数缺口清单_20260930.md) | 36项参数来源、未知项和补证任务 | 非空、数值合法、来源明确三者分别检查 |
| [原深度分析报告](R16到R20_6G-TSN迁移深度分析报告.md) | 历史差异分析与候选方向 | 保留参考；已被总方案修正的结论不作为运行前提 |
| [来源登记](SOURCE_REGISTER.md) | 资料版本、状态和使用边界 | 新执行配置采用稳定source_id，原文S编号按所属文档解释 |
| [旧迁移准备清单](../MIGRATION_R16_TO_R20.md) | 第一轮最小继承记录和15项清单 | 不与35项映射编号混用，完成状态以执行记录为准 |
| `assessment_20260930/` | 本地全文、官方归档、代码核查及CSV/JSON | 证据；旧检查输出是历史快照，不替代本次运行结果 |
| [模型边界](MODEL_BOUNDARY.md)、[事件合同](EVENT_CONTRACT.md) | 阶段1落地文件 | 将总方案转换为后续代码需遵守的定义 |
| [冲突登记](CONFLICT_REGISTER.md)、[执行记录](MIGRATION_PROGRESS.md) | 已处理冲突与任务状态 | 每阶段记录依据、验证和能否继续 |
| [G2首版配置与验收依据](G2_MODEL_DECISIONS.md)、[阶段3独立手算](STAGE3_MANUAL_VERIFICATION.md) | 首版容量、失败、反馈、CQF及完整1 ms预算 | 记录29项闭合、A/B/C依赖、来源/假设与验收；以运行配置为最终值 |
| [阶段4事件内核](STAGE4_EVENT_KERNEL.md) | G4实现、优先级、状态机及有限案例证据 | 冻结G2/G3后最小实现；不含baseline/RL |
| [阶段5Baseline审查](STAGE5_BASELINE_REVIEW.md) | 首轮历史与当前接口/trace | 当前结论由下列忠实性审查及G5凭证确定 |
| [阶段5核心策略忠实性](STAGE5_BASELINE_FIDELITY.md) | 两篇可复现性审计、Fidelity Matrix与训练证据 | 作者忠实性仍未认证；旧G5=false不覆盖新版准备状态 |
| [G5验收修订](G5_ACCEPTANCE_REVISION.md) | 路线A建议、修改前后与实施授权 | 仅G5的版本化研究设计补充，明确保留原fidelity=false |
| [FDRS专项忠实性证据](FDRS_FIDELITY_EVIDENCE.md) | 最新矩阵证据表、原图重建、训练时钟和奖励反例 | 数学文字意图与作者实现区分；不能由运行成功认证忠实性 |
| [FDRS不可唯一复现边界](FDRS_REPRODUCIBILITY_LIMITATION.md) | 已检索/未取得材料及G5定义问题 | 保持门槛，G5=false；不擅自接受A/B或R1假设 |
| [35项执行任务定位](MIGRATION_TASKS.md) | 现有映射的责任阶段及落实状态 | 边界审查、参数登记与代码完成分别记录 |

## 2. 唯一执行链路

**阶段1模型冻结 → 阶段2参数与来源闭合 → 阶段3手算模型验证 → 阶段4独立目录代码适配 → 阶段5公平baseline → 阶段6无虚拟队列RL → 阶段7迁移验证 → 阶段8创新机制接入及同协议验证。**

阶段7检验基础模型和baseline，阶段8检验创新增量；分析与敏感性不提前成为独立创新。原R16源码、历史结果和权重不修改，新模型不调用原CTU/SIC空口。

## 3. 已确定与待验证

已确定：单aNB研究范围；配置服务机会为首版接入抽象；4 GHz/TDD/30 kHz候选被选作本轮边界；CQF独立时钟；应用期限与无线KPI分开；PPO优化思路可后续参考。

当前V2已联合闭合并重新验收：G1/G2/G3=true；原29必要空值0，当前81字段/70selected/11暂缓，18来源，70测试与47独立断言通过。业务20byte/4ms/1ms及CQF保持；标准能力条件预算7124ticks与应用准备研究复用分开，非均匀UL窗口slot0 7–8/slot1 5–6、12PRB。首传.625ms、一次重传1ms，最终余量0显式保留；CQF入口39.0625us。详细[联合决策](G2_MODEL_DECISIONS.md)及[当前独立报告](STAGE3_MANUAL_VERIFICATION.md)。旧G2/G3失败及误前提配置保留归档，不代表当前状态。

待方法验证：报文局部状态的信息增量、虚拟服务预测的可辨识性、独立校准和可信度调节收益。第三项分析创新尚未确定。

## 4. 阅读与核查范围

顶层方案、参数表、映射、旧清单及研究计划已按全文核对。原始标准资料用于复查有关条款；它们的版本与文件哈希保留在配置及读取清单中，不以网页标题替代正文。38.960档案本次再次返回403，仍为全文待取得，不参与参数推导。

## 5. 当前验收入口与阶段边界

- 当前事实：[MIGRATION_PROGRESS](MIGRATION_PROGRESS.md)、[G2_review](execution_20260930/G2_review.json)、[G3_review](../artifacts/stage3/G3_review.json)、stage_status；G1重核为G1_v2_reclosure_recheck.json。
- G2：python -m r20_6g_tsn.validate_g2_readiness --write-evidence，本轮退出0；typed来源条件、单包/所有允许时序路径、CQF周期突发及70测试闭合。当前值清单G2_v2_parameter_closure.json；旧parameter_closure保留历史。
- G2之后立即G3：python -m r20_6g_tsn.verification.validate_stage3 --write-evidence，本轮退出0，当前配置独立原始参数推导，五组均通过；47断言、后置helper/当前G2整数差值0。
- 六组有限候选：python -m r20_6g_tsn.verification.evaluate_g2_candidates；candidate_comparison.json，不是训练/模拟或调参搜索。
- [首版配置](../configs/study_profile.json)、[V2研究假设](G2_RECLOSURE_ASSUMPTIONS_V2.md)、[来源](SOURCE_REGISTER.md)；18source原件/版本/哈希保留，旧V1错误前提不再作为运行来源解释。
- 历史原6028快照在artifacts/stage3/frozen_G2；本轮进入时纠正后失败凭证/脚本/报告在artifacts/reclosure_v2/entry，manifest绑定，不能覆盖当前验收结果。
- 当前G1/G2/G3/G4=true，G5=blocked/false，G6–G8 not_started。**阶段5部分完成，尚未满足完整核心文献baseline要求**；原10源码、G4内核及旧凭证不变；仅文献FDRS重训，自己的RL/虚拟队列未迁移。
- G4入口：python -m r20_6g_tsn.verification.validate_stage4 --write-evidence。12确定案例、106检查，G3五组逐tick复现；46新增测试/116总测试通过。[G4凭证](../artifacts/stage4/G4_review.json)、[完整轨迹](../artifacts/stage4/traces/one_retry.json)、[规则及API](STAGE4_EVENT_KERNEL.md)。
- 阶段4输入及来源版本不变；同刻明确完成/到达/门控/入队/资源/deadline顺序。观察截断与完整drain区分；未交付/晚交付仍计全生成分母。没有随机实验或学习接口。
- 阶段5执行：python -m r20_6g_tsn.experiments.run_baselines，FIFO/EDF共享11个确定trace场景，输出22完整回放；python -m r20_6g_tsn.verification.validate_stage5 --write-evidence，当前207测试/163原检查+42核心专项检查通过，但核心策略忠实性未闭合，正式native退出2。[G5凭证](../artifacts/stage5/G5_review.json)、[案例核查](../artifacts/stage5/case_comparison.json)、[审查与剩余任务](STAGE5_BASELINE_REVIEW.md)。
- 19个方法/框架家族清单baselines/inventory.json；13项新增来源核读账baselines/source_manifest.json，保持canonical G1～G4来源登记不变。FDRS完整DRQN/QMIX A/B论文重实现及共同gateway offset已运行；矩阵/奖励时钟语义仍待认证；Joint AoS保持组件。G5未通过，不进入阶段6。
- 风险：重传最终余量0；CQF strict入口<1200ticks=39.0625us、buffer峰值无空位；p=.1为可替换压力点而非标准UL真值/HRLLC证明。后续变更条件、jitter、背景或物理映射必须重新验收。

## 6. 当前核心策略证据（本轮）

- 主baseline FDRS；Baselines家族仍19，不增加方法名。A/B是同一论文的两组解释，不是两篇独立算法。
- python -m baseline_training.train_fdrs：各500episode，固定seed42，共用预生成dataset/同一G4内核，保存config/runtime/logs及initial/best/last hashes。文献baseline训练经最新用户授权，不代表进入阶段6。
- python -m r20_6g_tsn.experiments.run_core_baseline：冻结11场景×4标签44回放；所有比较方同gateway入口，FIFO/EDF完整原轨迹不变。输出artifacts/stage5/core_fidelity/replays。
- python -m r20_6g_tsn.verification.stage5_core_cases：9专项case+矩阵A/B窗口与未来信息反例，42检查；fixture不称原作者策略。
- [Fidelity Matrix](STAGE5_BASELINE_FIDELITY.md)、core_fidelity/fidelity_review.json、prior_gate_recheck.json、当前[G5](../artifacts/stage5/G5_review.json)是最新事实。37新增/207总测试；G1～G4保护输入/原10源码哈希不变。
- G5仅忠实核心policy认证仍阻塞：矩阵/队列slot语义与reward/训练clock语义未闭合；不能将运行成功、同一checkpoint或普通假设登记自动当作忠实性通过。G5=false，G6 not_started；未作研究设计变更。

## 7. 最新FDRS语义取证入口（2026-10-01）

- 最新事实：[FDRS专项证据](FDRS_FIDELITY_EVIDENCE.md)、[不可唯一复现边界](FDRS_REPRODUCIBILITY_LIMITATION.md)、artifacts/stage5/fidelity_semantics/fidelity_review.json；旧实现轮207项记录保留历史。
- 独立算式：python -m r20_6g_tsn.verification.fdrs_semantics --write-evidence。数学/快照检查通过不代表fidelity通过。
- 忠实性入口：python -m r20_6g_tsn.verification.validate_fdrs_fidelity --write-evidence；当前应返回2（未解决语义），证据失败才返回1。
- G5入口仍使用validate_stage5 --write-evidence；加入证据完整性检查，没有放宽核心策略门槛。新增19测试/总计226，回归通过状态以[G5凭证](../artifacts/stage5/G5_review.json)为准；共享11场景/4标签44回放。
- 算法/config/权重本轮未改、未继续500episode训练。矩阵文字意图左移和global reward/decision-t折扣明确；作者矩阵/槽原点、terminal credit/1000iteration语义未认证。原计划与当前“忠实”边界需显式研究决策；G5=false，阶段6禁止。
- 本轮最终回归：226项测试通过、44共享回放通过、G3 47断言与G4 106检查通过；fidelity/G5 native退出2，G5=false。35算法/16训练产物/87保护文件/原10源码均未变。

## 8. 当前G5-PAPER-v2验收与授权边界

1. 读取G5_ACCEPTANCE_REVISION.md；原保护方案不改，旧规则/凭证快照artifacts/stage5/g5_definition_revision/entry/manifest.json。
2. configs/g5_acceptance_v2.json定义准备门槛；configs/g5_paper_baseline_declaration.json绑定FDRS身份、A/B+R1及所有接受限制。
3. verification/g5_paper_readiness.py独立判断声明、原证据完整性、35算法/16训练产物及87保护/原10源码不变，并重放44固定trace，逐字段比对原参考（仅CPU耗时除外）。
4. 正式入口仍为python -m r20_6g_tsn.verification.validate_stage5 --write-evidence；版本ID、规则/文档/代码/测试/输入哈希全部入凭证。结果为artifacts/stage5/G5_review.json及g5_definition_revision/paper_baseline_review.json；通过才更新stage_status。
5. 严格作者fidelity仍由原validate_fdrs_fidelity判断：当前返回2，不能将准备状态通过解读为author-faithful。旧inventory中的uncertified是该轴的历史标签，新增声明不改算法或旧清单。
6. 新增15验收反例；完整测试数及通过状态以新凭证为准。无新增训练、无Joint新实现、无性能排名。
7. 若G5-v2通过，只有阶段6技术前置满足；本轮stage6_allowed=false、stage6_entered=false，G6–G8未开始。

本轮正式结果：241项测试全通过，44回放重复一致，G5-PAPER-v2通过；原作者fidelity审查保持未认证。进入阶段6的技术前置满足，但当前不启动阶段6。
