# 阶段7：迁移综合验证与研究基线冻结

日期：2026-10-02。遵循原八阶段：阶段7验证迁移，阶段8才接入创新。最终状态以 `artifacts/stage7/G7_review.json` 与 `execution_20260930/stage_status.json` 的实际哈希验收为准。

## 1. 范围与工程修复

原G1～G6已在进入时实际核验，并归档285项绑定文件的原始字节。旧阶段2的 `test_arbitrary_populated_legacy_fields_cannot_enable_training` 隐含G5关闭，而当前合法G5已打开；legacy的17个tracking字段本来不是生产模型输入。现给该测试显式传入本地 `stages` 副本，将G5置为blocked，保留原负面断言。生产 `assess_readiness`、模型、策略均未改变。已有当前G5开放/关闭两组反事实测试仍保留。

常规入口：`python -m unittest discover -s r20_6g_tsn/tests -v`。Stage7正式入口直接执行它，也执行原Stage6 runner进行回归；Stage6 runner的旧wrapper不再是全绿的必要前提。增加测试，禁止当前测试调用生产隐式gate loader，以证明fixture显式传参。当前Python未安装pytest，未声称运行pytest；若以后安装，正式G7入口会同时检查pytest。

### 历史保护与当前测试版本必须区分

原凭证、原模型/算法/config/权重、历史文档与快照不覆盖。**当前两份测试/证据代码发生了明确版本修订**：旧阶段2测试，以及 `verification/fdrs_semantics.py` 的测试版本完整性识别。后者同时公开旧字节检查与当前显式认证结果；没有将旧hash冒称为新hash。

`artifacts/stage7/test_fixture_revision.json` 仅允许这两条路径，要求归档旧hash及当前新hash同时匹配。`recertification/G2～G5_review.json` 是继承原模型证据的测试版本后继凭证；原凭证保持字节不变，stage_status指向后继版本。它们与本轮完整回归共同构成当前认证，不能把原历史测试数当作本轮测试数。G1/G6原凭证的绑定输入未变化，无须更换；G6训练另在本轮重验。原10份R16、35份FDRS算法文件、16份FDRS训练产物的实时检查继续执行。

## 2. 固定评估集与来源

先固定 `configs/stage7_experiment.json`、`scenarios/stage7_evaluation.json` 和 `artifacts/stage7/suite_precommit.json`，后运行策略；不按策略表现选择场景。

24类扩展定义，每类固定trace seed 101/202/303，共72场景，另保留原11确定场景，合计83。每个场景运行FIFO、EDF、FDRS-A、FDRS-B、PPO without VQ，共415份回放；每份均重新构造策略/加载checkpoint再运行一次，共830次执行。每份保留完整事件、packet状态、决策、指标、overlay及实际环境fingerprint。

| 维度 | 冻结验证场景 |
|---|---|
| 负载 | 250、1000、约1800、2400 pkt/s；16 ms生成后完整drain |
| 流/期限 | 单流；双流同deadline；双流1/2 ms；arrival phase 768 ticks |
| 无线 | p=0/.01/.1/.3/1；按packet/attempt预生成；强制fail→success；两次尝试完全相关反例 |
| CQF | phase=0、976、2640、2639 ticks；原边界前/相等/后案例 |
| 时间扰动 | forwarding +31 ticks（1 μs向上舍入）；feedback +768 ticks（25 μs）；arrival phase +31 ticks |
| 容量 | 11 PRB=319 bit；8 PRB=228 bit；原12 PRB=350 bit |
| 背景/突发 | CQF入口每两周期1包与同批次2包；后者应出现8/16包overflow，不应把实际损失误判为模型异常 |

上述是**明确研究反例**，不是新增冻结标准参数。基准20 byte/4 ms/1 ms、NR能力条件、12 PRB、p=.1及CQF输入不变。强制重传的序列不是按p随机采样；相关失败反例不使用iid可靠性解释。配置、trace与overlay都进入哈希。

容量扰动重新用冻结RE近似式独立计算：`floor(PRB × (24−6) × 4 × 434/1024) − 16`，PDU `(20+12)×8=256 bit`；不替换为精确NR TBS。时间扰动先整数化，模拟器内无浮点累加。`effective_integer_config`的实际字段与显式overlay是有效输入；其normalizations保留基准初始转换记录，不能当作overlay的新来源。

背景场景是**CQF-only入口反例**，没有声称已验证同时无线业务与隐藏背景入队；同步扫描是arrival phase扰动，没有引入不完美时钟观测。这两项限制保留给后续扩展。

## 3. 独立数学边界与发现

| 边界 | 结果与适用范围 |
|---|---|
| 无线 | 2个合法UL机会/ms，每机会1个TB，最多2000 attempts/s；350 bit可装1个256 bit PDU |
| CQF | 125 μs、gate1包/周期，8000 pkt/s；100 Mbps/84 byte wire给18包/周期物理预算，但gate/buffer限制为1 |
| 业务 | 冻结250 pkt/s；iid p=.1下平均1.1尝试，275 attempts/s；最坏500 attempts/s |
| 相位0首传 | entry12512、service15360、delivery19200 ticks=.625 ms |
| 相位0一次重传 | retry-ready20292、UL20856–23048、decode24144、entry25680、service26880、delivery30720=1 ms |
| 重传CQF入口余量 | 1200 ticks=39.0625 μs；strict入队，增加1199 ticks仍同批次，增加1200 ticks使交付34560=1.125 ms |
| 重传最终余量 | 0 ticks；这是特定相位的候选可达性，不是全场景硬保证 |
| buffer | 两个轮换buffer每个1包；无背景且无offset时无线入口相邻间距13168 ticks大于两个CQF周期7680；单批次2包反例必有1包溢出。FDRS offset可重排入队，必须另按实际entry验证突发，不能只套用无线间距 |

**新增独立反例：相位0的.625/1 ms不是任意arrival phase的时延保证。** 枚举1 ms日历中的全部30720个整数产生相位，在无竞争/无gateway offset/固定CQF相位下：

| 尝试数 | 最短候选时延 | 最长候选时延 | 满足1 ms的产生相位数 |
|---|---:|---:|---:|
| 1 | 16988 ticks（约.5530 ms） | 36187 ticks（约1.1780 ms） | 25253 / 30720 |
| 2 | 30156 ticks（约.9816 ms） | 49355 ticks（约1.6066 ms） | 565 / 30720 |

产生相位564 ticks仍赶上首UL；565 ticks使首准备跨过窗口，完整重传候选超过期限。实际scheduler会按公开乐观deadline mask拒绝不可按期的UL，不会伪造上述超期候选成功。feedback+25 μs也使重传错过第二机会。该结果不要求回退G2/G3，因为其认证对象是冻结的相位0业务；它限制后续实验中对相位/鲁棒性的推广。

每份回放独立检查：整数、实际UL起止、容量、解码/反馈、每次准备、重传次数、公开日历可达下界、strict CQF边界、service完成、buffer/gate上界、deadline及全生成分母。实际低按期率、过载丢包和预期溢出允许存在；超出物理/记账边界才是验证失败。

## 4. 共享环境、公平性和信息权限

五个标签使用同一预生成traffic/attempt outcome/gateway入口、UL资源、CQF phase、packet deadline与整数配置。检查实际kernel输入字典，不能仅靠贴同一trace标签；逐场景五个实际fingerprint必须完全相同。结果重复逐字段比较，仅排除CPU wall-clock耗时及cost聚合，事件/决策/metric不能排除。

FDRS原生动作是gateway injection offset，radio仍FIFO；PPO/FIFO/EDF是UL选择，默认gateway offset=0。共同物理环境不代表相同原生动作空间；不宣称这项差异消失。

PPO actor/critic仅接收同一31维Observation；mask只用当前ready、预算、资源互斥及**公开日历的乐观成功时序**，不读取未来TB outcome或真实隐藏CQF状态。新增反事实测试改变未来TB、future arrival、私有CQF队列后检查Observation/mask/actor概率/critic值。已有decode后反馈前不可见测试继续执行。

没有新虚拟队列、Lyapunov项、constraint状态或创新reward。

## 5. Reward与统计

冻结reward仍是“决策窗口内新增的真实按期交付数”。独立从`packet_delivered`事件与整数deadline重新计数：初始reset处理过的交付作为initial_reward；每个UL窗口按 `(decision_tick, next_tick]` 分配新增事件；同tick交付的完成优先级先于UL决策。检查唯一packet delivery、每窗口reward、terminal尾部、总和与metrics一致。

测试覆盖历史reward不能重复、idle继续推进的真实新增交付可以获奖、late delivery不给奖、两次失败保留分母、重复奖励与提前伪造交付被拒绝。415份回放中PPO各场景的reward与真实按期metric全部一致。

记录成功条件mean/p95/max时延、按期/未交付/late/overflow、资源、重传和CPU决策成本。不拿成功条件时延掩盖损失。Wilson95只是名义iid参考区间；队列/相关错误/同trace的多方法比较不满足独立packet条件，**不是正式依赖性置信区间或1−10^-5可靠性认证**。本轮不作算法性能排名。

## 6. PPO有限稳定性与可重复性

保留原seed42/7的24 episode配置、dataset、训练产物；新增seed19及从头seed19_repeat，各24 episode、624 UL decision steps、96更新。无超参数调优，无best选择。所有loss/gradient有限、reward匹配、episode完整，存在合法非idle选择。

在固定竞争场景、只对非强制idle状态测量平均entropy：seed42=.0660，seed7=.2487，seed19=.1529；没有完全塌缩。greedy动作可集中在同一candidate index，这不能证明最优或有效学习；这里只检查可运行、非全idle、有限分布。训练episode业务/失败不同，return走势不能直接解释为学习增益。

seed19与repeat的initial/last checkpoint、日志、manifest逐字节一致。三seed均fresh加载checkpoint后事件/动作/metrics重复一致；415份回放均重新初始化再重复。保证限定当前CPU单线程/数值runtime版本，未声称跨GPU/库版本逐字节保证。

## 7. 阶段8冻结项

`artifacts/stage7/baseline_freeze.json` 绑定62个原模型、adapters、baseline、训练来源/权重、dataset、共同suite/protocol文件。正式PPO消融参考仍是预先选定**seed42 last**，不是按新评估结果择优。checkpoint SHA256：`fb1247dfbae8eba7d091e6b745baecb5a6363a9af4df10bb1351d273bc2bf064`。

固定：Observation31、候选上限4、Action5、mask、真实按期reward、每UL决策时钟、gamma=.9、GAE=.95、网络128×2、Adam、clip、训练recipe/随机性划分、last规则与评估协议。超过4个合法候选必须显式报错，未藏入top-k。阶段8的without-VQ分支应保留原文件；创新分支明确登记VQ相关差异、单独训练，在同一冻结83场景评估，不能顺带优化纯PPO来混淆消融。

FDRS始终标记 **FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)**，保留A/B、R1与framework/复现假设；author fidelity=false，G5依据G5-PAPER-v2。

## 8. 验收与下一阶段

命令：`python -m r20_6g_tsn.verification.validate_stage7 --write-evidence`。它重新检查G2来源条件、G3独立47断言/差值、G4 106检查、G5原44回放、G6训练，运行常规discovery与历史formal runner，再判定suite、reward、causality、稳定性和冻结文件。

新增31项Stage7测试，总数309；最终通过状态/退出码及所有输入哈希见G7_review.json。G7通过只允许进入阶段8，不自动执行。当前未接入任何虚拟队列或创新机制。基线在所声明有限环境中足以冻结；不推广成任意流数、任意时钟误差、校准6G信道或高可靠性保证。

严格当前认证调用 `verification/stage7_readiness.py::verified_stage7()`：除了通用凭证哈希，还检查仓库外层的数值baseline runtime及全部freeze。不能只用通用gate checker遗漏 `rl_training/` 与 `baseline_training/` 的实时变更。两项专项反例测试保证外层代码变化或失效凭证不能通过。
