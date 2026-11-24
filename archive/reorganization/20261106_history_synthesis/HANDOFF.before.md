# 当前研究开发任务交接

**最新授权执行：状态文件读写修复及无业务后台验证通过；相同K-J1、配方和主终点的工程后继于2026-11-06 20:14:15独立后台启动，工作PID37468、监督PID26988。前次失败22.13分钟继续计费，本次只使用原剩余127.87分钟（工作最多114.87分钟）；预计70–115分钟，启动身份确认后不轮询。结束自动核验结算。当前状态见[一屏进展](ACTIVE_RESEARCH_STATE.md)，技术记录见[修复说明](r20_6g_tsn/artifacts/kj1_window_residual_value_v1_iofix1_20261106/ENGINEERING_REPAIR.md)。下文保留前次记录。**

**结束状态复核：最新WINDOW残差价值任务已因状态文件替换WinError 5提前退出；仅WINDOW参考完成，业务训练0更新、开发评价0/8，三方比较和主终点均不可判定。已有材料核验通过，任务未完整完成。下一步先修复并验证后台状态文件读写，不据此换场景或否定VQ；本轮未重启。详见[一屏进展](ACTIVE_RESEARCH_STATE.md)。下段为启动时记录。**

**最新：固定K-J1的“WINDOW基线＋行动后残差价值学习”统一有限开发包已完成实现、独立审查和8项启动核验，于2026-11-06 19:58:37（北京时间）独立后台启动，工作PID16004、监督PID15768。[协议](r20_6g_tsn/artifacts/kj1_window_residual_value_v1_20261106/protocol.json)与输入已冻结：完整及时E2为主终点，周期保护保持，总帽150分钟，预计60–110分钟。TRAIN0固定结构性选点的完整接续标签由两臂共享，2个模型seed、TRAIN1共8条最终开发评价；原业务、期限、资源和确认封存不变。启动后不轮询，退出自动核验结算，无自动续训。此处只记录启动，当前／结束状态以[一屏进展](ACTIVE_RESEARCH_STATE.md)为准；原结果与停止保持。下面保留历史交接。**

**当前入口更新（2026-11-06）：用户随后明确授权固定K-J1的一次收束验证，现已完成。WINDOW在两相位分别比SCORE多交付10/6条、比MATCH多9/5条，周期保护保持；资源效率副终点未通过，未建立VQ/学习独立增量。保留K-J1，不自动换场景或追加训练。最新状态与费用见[ACTIVE_RESEARCH_STATE.md](ACTIVE_RESEARCH_STATE.md)及[收束报告](r20_6g_tsn/artifacts/kj1_window_closeout_v1_20261106/REPORT.md)。下文保留原UWiCORE交接的历史内容和当时边界，不作为后来授权的当前状态。**

核查日期：2026-11-06。工作区：`C:/Users/KPP/Desktop/复现/Uplink_5G_TSN`。

**交接状态：暂停代码修改。最近授权的UWiCORE来源核查已完成，决定停止直接迁入当前共同模型或进入VQ-RL训练；保留来源参考、共同基线及冻结结果。此次交接只新增本文件，不修改模型、算法、配置、目标文件或已有产物。**

本文件依据实际Git状态、差异、代码、保存结果和SHA-256核验编写。标记含义：**【已验证】**为本次读到的文件事实或直接复核；**【历史记录】**为已保存运行报告所记载、此次未重跑的结果；**【推测/提案】**不作为实验结论；**【待确认】**表示证据或接口尚未绑定。停止投入的决定不等于证明VQ-RL普遍无效。

## 1. 原始需求与最终验收标准

### 本次所交接的直接任务

用户要求：保留当前共同基线和冻结结果，只读核查UWiCORE生产流程数据，明确业务合同、容量、持续竞争、因果信息及RL控制范围，判断是否存在简单规则尚未覆盖、值得VQ-RL发挥作用的空间，并形成采用或停止决定。暂不改模型、不运行实验或训练，不挑负载、不添加人为约束制造优势。

项目长期目标见[THESIS_GOALS.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/THESIS_GOALS.md)：面向6G-TSN混合流的VQ引导RL调度；需要有业务意义的联合收益和匹配的可部署强对照。允许合理科研抽象，不要求完整工业部署或完整3GPP实现；也不要求在投入任何学习诊断前先证明RL必胜。

依据上述任务归纳的验收标准，不是新增训练准入协议：

| 验收项 | 当前结论 |
|---|---|
| 来源版本可追溯，核对实际字段、单位和完整记录，保留与说明文件的差异 | 已完成；固定提交、原ZIP、哈希、全量普查和语义检查均保存 |
| 解释原消息、期限、可靠性、网络映射与当前资源是否相容 | 已完成范围内判断；直接映射至当前共同出口有容量必要条件失败，原工厂真实映射仍未知 |
| 区分持续到达、可行的资源竞争、简单规则缺口及VQ-RL增量 | 已完成；前者有来源结构，后三者不能混同，尚无策略增量证据 |
| 给出明确采用/停止决定及适用范围 | 停止直接迁入/训练；保留业务参考，不作普遍无效结论 |
| 保留共同基线，不运行仿真、策略实验或训练，不改原负载和评价 | 已保存决定与冻结核验相符；本次交接再次核对通过 |

科学交付是上述限定结论及证据，不是必须找到适合VQ的正结果。最新直接入口是[UWiCORE报告](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106/REPORT.md)和[decision.json](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106/decision.json)。

## 2. 当前代码实际状态及已修改文件

### 2.1 Git实际状态

【已验证】当前分支为`main`，HEAD为`d1ae06c957ad983059630e5d5c941f18c554f450`；最近提交时间2026-09-30 22:35:40 +0800，标题为`feat(migration): validate sourced parameters and enforce stage gates`。

创建本交接文件前：

- `git diff --stat`：15个受跟踪文件修改，2267行新增、1261行删除；部分差异含换行变化，行数不代表科研工作量。
- `git diff --cached --stat`为空，没有已暂存差异。
- `git status --porcelain=v1 --untracked-files=normal`有1182个未跟踪条目，目录可能折叠为一个条目，**不是1182个文件**。
- 根目标/状态文件、研究目录和本轮审计目录均不在当前HEAD的跟踪清单中；审计的两个`.log`还受忽略规则影响。因此仅查看`git diff`或检出HEAD不能恢复当前研究状态。
- 写本文件前不存在根目录`HANDOFF.md`。本次不提交、不暂存、不清理或回滚现有差异。

以下15项是**交接开始时已经存在的工作区差异**。已检查实际diff；没有依据将它们归为最近UWiCORE任务的修改，也不据此认定每一项的作者或全部历史正确性。

| 文件 | diff实际内容概括 |
|---|---|
| [.gitignore](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/.gitignore) | 明确被忽略的日志/检查点可能仍是科研证据，增加恢复包及临时索引规则 |
| [README.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/README.md) | 项目入口、目录职责及恢复/整理说明 |
| [MIGRATION_R16_TO_R20.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/MIGRATION_R16_TO_R20.md) | 较早迁移记录及主线路线澄清 |
| [无线目录README](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/README.md) | 共同模型、学习桥接、VQ/PPO及历史证据的阅读地图 |
| [migration_profile.json](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/configs/migration_profile.json) | G2 V2状态、来源补充及旧字段用途限定 |
| [source_registry.json](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/configs/source_registry.json) | 来源列表由12项变为18项 |
| [study_profile.json](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/configs/study_profile.json) | schema 1→2；参数记录55→81，增加时间基准、准备能力、资源/开销及证据字段 |
| [DOCS_EXECUTION_INDEX.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/DOCS_EXECUTION_INDEX.md) | 旧G2/G3及后续阶段证据导航 |
| [EVENT_CONTRACT.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/EVENT_CONTRACT.md) | 旧非均匀日历、显式事件和时序边界 |
| [MIGRATION_PROGRESS.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/MIGRATION_PROGRESS.md) | 旧阶段闭合、准备时延勘误和验证记录 |
| [MODEL_BOUNDARY.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/MODEL_BOUNDARY.md) | 旧G2 V2单流范围及研究假设；不是当前K-J1场景的替代合同 |
| [SOURCE_REGISTER.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/SOURCE_REGISTER.md) | 旧来源适用条件及联合闭合记录 |
| [stage_status.json](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/execution_20260930/stage_status.json) | 历史阶段状态和证据路径更新；不授予当前训练资格 |
| [parameters.py](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/parameters.py) | 参数schema/证据类型、整数时间基准、NR条件、日历重叠及容量校验 |
| [test_parameter_contract.py](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/tests/test_parameter_contract.py) | 对应schema、重叠反例及门状态隔离的测试修改；此次未运行该测试 |

### 2.2 最近UWiCORE任务实际新增的内容

独立目录：[uwicore_source_readonly_v1_20261106](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106)。共有18个文件，包括清单自身；清单冻结其中17项，并绑定9项已有输入。

| 文件组 | 用途及状态 |
|---|---|
| `README.md`、`Smart-Manufacturing-Dataset.zip`、`retrieval.json` | 固定版本原件、成员清单和下载/哈希信息；没有改写原源 |
| `audit.py`、`audit.log`、`audit.err` | 只用Python标准库扫描三份CSV，核对数量、单位线索、合同、流和到达统计；错误日志为空 |
| `census.json`、`contracts.json`、`flows.json` | 完整普查、35种合同组合和263条有向业务流统计 |
| `semantics_review.py`、`semantics_review.json`、`statistics_batches.json` | ACK可匹配性、图像簇和统计批次检查；曾修正JSON集合序列化问题 |
| `bounds.py`、`bounds.log`、`derived_bounds.json` | 对保存统计做解析容量检查，包含宽松CQF周期边界余量 |
| `REPORT.md`、`decision.json`、`freeze_manifest.json` | 停止决定、范围、交叉验证和完整性凭证 |

【已验证】上述三个Python脚本是独立来源分析脚本，不调用项目调度器、网络环境、actor或优化器。它们执行时会写同目录结果，因此**不要在冻结原目录直接重跑以覆盖现有证据**。本次交接只读取它们，没有执行它们。

固定源为[UWiCORE提交9298540](https://github.com/uwicore/Smart-Manufacturing-Dataset/tree/9298540c4879598f63c1f7163d7c9901cfb878a7)。ZIP为97086456字节，SHA-256：`8dc05488302b486c2cde858ddc167c37c6535696f01152264248dcaf7ed9ea89`。这是Visual Components生产流程仿真输出，不是无线抓包。未与Zenodo旧发行包混用。

### 2.3 现有共同代码及旧运行的保留状态

【已验证】[minimal_preflight_v1](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/research/standard_nr_kj1_minimal_preflight_v1.py)中的时间基准为30720 tick/ms，CQF周期3840 tick，即125us；每周期12500bit、最多3帧。相应共同出口等效容量100Mbps。[shared_observer_v1](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/research/kj1_monitor_shared_observer_v1.py)仍按20B绑定解码记录。这些是当前研究子域，不是NR通用容量。

当前研究代码和最新大量产物是未跟踪文件，不应用旧G2配置自动覆盖K-J1行为。HARQ、消息可用/组包和因果合同的具体后继仍按[无线核心地图](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/README.md)及对应冻结清单阅读，不能按版本号删除前身。**没有实现UWiCORE导入器、UWiCORE网络映射、对应VQ或PPO场景。**

【历史记录，文件已核对】上一监测候选使用固定IID源、32次SR/40ms BSR配置及共同控制器；保留[OLDEST完整结果](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/kj1_monitor_demand_origin_v1_20261106/FINAL_REVIEW.json)、[SURVIVAL停止结果](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/kj1_monitor_survival_origin_v1_20261106/FINAL_REVIEW.json)和[同范围结算](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/kj1_monitor_survival_result_review_v1_20261106/result.json)：

- OLDEST为`COMPLETE`，完整6秒业务及结算至6051ms。
- SURVIVAL为`COST_STOP`，停止于4965ms，`complete_business=false`；停止原因是计算帽，不是已证明的协议或周期保护错误。记录中的worker已退出；没有待自动续跑的授权。
- 同0—4965ms范围，监测及时均49701、周期及时均7448，DCI均49709、动态PRB-symbol均1193016，启动后DOWN均0。SURVIVAL启动DOWN少0.83675流秒，约4.5613%；这支持简单规则改善启动，不是VQ收益。
- 完整配对判据仍为`None`。从公共保证推得6000ms前新增DOWN上界为0，不等于完整6秒的交付、周期、资源均已运行验证。
- 最新状态记录累计9073.420秒，剩余计算0；9600秒总帽下526.580秒只供保存/结算，不得当作新实验预算。

[ACTIVE_RESEARCH_STATE.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/ACTIVE_RESEARCH_STATE.md)仍以SURVIVAL结算为顶部状态，尚未加入UWiCORE结论。本次按“只新增交接文档”的要求保留它，UWiCORE最新结论以独立报告为准。

## 3. 已运行检查、结果与失败原因

下表把来源检查、历史运行和此次交接核验分开；没有以“有测试文件”冒充“测试通过”。

| 检查/运行 | 可复核结果 | 证据与限制 |
|---|---|---|
| 前轮原件获取与身份检查 | README和ZIP记录了Git blob SHA-1、SHA-256和大小 | `retrieval.json`；此次重新核对冻结SHA-256，未重新下载 |
| 前轮`audit.py`完整扫描 | 12757920条通信、832930条位置、213056条状态；通信时长68524.4742732秒；保存耗时88.687秒 | `audit.log`/`census.json`；通信Iteration连续、字段数及全局时间顺序检查通过，不代表字段语义无歧义 |
| 前轮`semantics_review.py`成功扫描 | 全量通信分母一致；5181段大图像簇、455208条ACK及统计批次已检查；保存成功耗时25.187秒 | `semantics_review.json`；不是运行网络或验证真实ACK时延 |
| 前轮语义扫描首次失败 | 读完后JSON保存遇到未转换的集合字段；当前脚本已将集合转成列表并删除原集合键，随后重新读取成功 | 报告记载；首轮完整错误栈及精确耗时未独立保存在审计包，不编造补齐 |
| 前轮`bounds.py`解析检查 | 1142轮统计超出宽松共同出口容量；统计及时率上界97.223%；图像单消息也超过100ms能力 | `bounds.log`/`derived_bounds.json`；有条件必要界，非策略实验或全局最优证明 |
| 此次交接的数据交叉核对 | 合同/业务流的数量和字节总和、语义扫描分母、统计合同分母共6项均一致 | 只读取现有JSON，未重新扫描原CSV或执行模型 |
| 此次交接的冻结核验 | UWiCORE 17文件/9绑定；OLDEST 37文件/1075绑定；SURVIVAL 38文件/1155绑定，均无SHA-256差异 | 核验约5.18秒；旧清单明示排除的可变启动器日志不在该结论内 |
| 此次Git核查 | 已查看status、未暂存/暂存diff、关键代码hunk及其余文件差异摘要 | 15项既有差异不能归属本轮；未对全部历史改动作正确性认证 |
| 此次临时diff摘要命令 | 首次误把`source_registry.json`列表当字典，出现`TypeError: unhashable type: 'dict'`；修正只读命令后完成 | 仅交接辅助命令故障，不是业务模型失败，未改仓库脚本 |

**未运行：** 本次及UWiCORE核查没有pytest/unittest全库、网络仿真、策略重放、三规则完整比较、BC/PPO训练或确认集实验。旧迁移文档里的“70测试”“47断言”等数字属于各自历史版本，不能写成本轮通过数。

来源扫描的300/180秒检查帽是各脚本停止检查，不是新实验预算或硬实时保证。成功步骤耗时不包括所有检索、首轮失败和结算成本，不能相加冒充精确全轮总耗时。

## 4. 已否定或停止的方案及原因

| 方案/解释 | 决定与依据 | 不能外推的范围 |
|---|---|---|
| 将全部相应UWiCORE业务按原合同直接送入当前共同100Mbps出口 | 停止。7527600B/100ms要求602.208Mbps；每60s统计批次6.3MB/500ms，1142轮即使加周期边界余量仍不可容纳 | 没有证明原工厂实际拓扑不可行；原数据不提供该共同链路映射 |
| 只看平均负载，认为除图像外就无容量问题 | 否定该论据。非大图像平均约1.941Mbps，但500ms统计突发仍超限 | 没有据此删掉图像或创建新低负载场景 |
| 用现有3秒生存时间/20B监测债务直接解释UWiCORE合同 | 不采用。原CSV规定逐消息期限/可靠性，业务端点和报文大小不同 | 未来有独立依据的合同适配仍可审议，但必须成为明确后继 |
| 把同时间ACK当真实无线反馈、把生产状态免费交给RL | 不采用。缺少唯一关联、接收时刻、上报路径及可见成本 | 可作为外生流程资料，不能据此宣称网络策略改善真实生产产量 |
| 看到突发或欠账就认定VQ-RL有收益 | 否定这种推论。不可行合同会积累无法偿还的债务；尚无同权简单规则的可控缺口证据 | 未证明简单规则最优，也未证明所有VQ/RL无效 |
| 自动续跑旧SURVIVAL、追加DEBT臂或PPO | 保持停止。旧计算预算耗尽，完整配对未完成，已有启动改善由简单规则实现 | 成本停止不能包装成科学不可行结论 |

统计容量结论的分母为41124条统计消息，至少1142条不可全部按期完成，及时率上界`1-1142/41124≈97.223%`。它保持原始时间差、500ms期限及完整批次；不是人为添加资源配额。每类原要求99.99%，该界排除在所假定共同出口上同时满足全部原统计合同。

## 5. 未解决问题、风险与依赖

1. **【待确认：来源合同】** README与CSV的消息大小单位、图像期限/可靠性、统计期限、AGV数量存在差异。当前按周期一致性及1kB/1MB示例解释Timestamp为秒、Data Size为字节，不能称已获发布者确认。图像同时间记录、相机#2/#3的64B同名消息也未擅自修正或删重。
2. **【待确认：网络映射】** 哪些设备/消息走无线、基站及网关归属、链路速率、共同瓶颈和上下行路径均未绑定。若以后给出独立网络配置，容量结论需在新身份下重算；不能把迁入失败说成所有网络配置失败。
3. **【待确认：公共信息】** 生产状态和生成时刻何时被调度器获知、ACK如何因新策略而生成、原期限如何报告，尚无共同因果接口。源真值可供离线评价，不能直接作为部署观察。
4. **【已验证限制：实现范围】** 当前固定小TBS、20B记录、业务身份和有限序列号域并不支持直接加载大消息及约19小时轨迹。若适配会改变场景/承载/动作语义，属于模型后继，不能称等价性能优化。
5. **【待确认：方法价值】** 尚未对UWiCORE运行EDF、紧迫度、非学习债务、短规划、BC或RL。没有算法排名、学习收益、训练成本或泛化结论。主问题仍是如何建立有来源且可行的控制问题。
6. **【推测/提案】** 可行后继中，VQ可能表达逐类及时服务欠账，RL可能利用流程阶段变化做跨期分配，或在业务非劣条件下降低在线规划成本。这些仅是候选职责，不是本轮已证明的收益空间。
7. **【交接风险】** HEAD早于多数当前研究工作，大量文件未跟踪且部分证据被Git忽略；不可用`git clean`/重置来“恢复干净项目”。旧恢复包的覆盖范围此次没有重新验证，不能承诺仅靠它恢复最新UWiCORE包。冻结哈希证明当前内容一致，不等于已经提交或异地备份。
8. **【依赖】** 当前审计用本地`C:/Users/KPP/miniconda3/envs/myenv/python.exe`及Python标准库，无项目环境/学习器导入；重现需要原ZIP和保存的JSON。重新核查网络资料、重新生成产物或开发后继不是本交接的隐含授权。

## 6. 下一步建议与必须保留的业务约束

**当前立即执行到此结束：交付本文件，保持暂停；不启动新的实现、实验或训练。** UWiCORE直接迁入已具有停止依据，不应再以换VQ位置或增加训练量来处理容量必要条件失败。

如用户以后要求重新审议，最小有意义的下一步是：先由业务独立确定研究通信子系统、完整消息合同及网络配置，明确其为何合理，再判断容量可行性、因果观察和动作是否有改变端到端结果的余量。新证据必须改变上述停止前提；不能仅因为换了名称或参数就重开。

只有形成可行的共同控制问题后，才考虑同信息、同资源的简单强对照与最小价值探针。无需预先证明RL必胜，但需要能改变下一步投入决定的可检验问题、主终点、逐类保护和有限预算。若没有这样的理由，应停止该候选，不自动寻找下一数据集或继续堆机制。

必须保留：

- 原应用生成起点、全部消息分母、消息大小和原期限；完整端到端结算及逐类保护。不把BSR、局部字节或无线成功代替完整消息交付。
- 当前共同基线、固定IID源、资源、SR上限、BSR配置、评价和重建频率按所属冻结版本保留；不添加随机接入恢复、不自动迁移旧收益到新模型。真正需要改变时建立明确后继，保留旧结果。
- 因果公共信息、反馈可见时刻及统一动作权限；有/无VQ、BC和强规则必须使用同一共同接口。未报告队列、未来生产状态、真实接收结果不能免费泄露给策略。
- 不以算法表现挑负载、阶段、种子或主终点；不为了VQ缩小图像、延长期限或排除困难业务。合理子系统选择或容量规划须先有独立业务依据。
- 开发与确认数据隔离，旧停止和预算边界保持；526.580秒保存/结算余量不能用于新业务计算。
- 后续如另获长运行授权，先估时；预计超过20分钟使用已经验证的持久后台方式，给程序号后停止主动轮询。此约定不授予当前任何新运行。
- 此次只允许新增`HANDOFF.md`。根状态、目标、代码、协议、冻结报告及原数据均保持；不要为了让文档“同步”而擅自修改它们。

交接阅读顺序：[THESIS_GOALS.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/THESIS_GOALS.md) → [ACTIVE_RESEARCH_STATE.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/ACTIVE_RESEARCH_STATE.md)的停止边界 → [UWiCORE REPORT.md](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106/REPORT.md)与[decision.json](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106/decision.json) → 有具体疑问时再查对应统计或代码，避免从历史“当前”记录自动启动旧任务。
