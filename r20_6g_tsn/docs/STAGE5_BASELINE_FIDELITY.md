# 阶段5核心策略可复现性与忠实性审查

日期：2026-10-01。当前结论：**FDRS条件化论文重实现已完整运行；忠实性尚未认证；G5=false，G6未开始。** 本文是Stage5追加审查，不替换G1～G4来源/参数/凭证，不放宽G5。

## 1. 验收依据与本轮选择

原八阶段方案Stage5要求共享配置、trace、种子、信息时点、资源及可追踪尾包；FDRS须有DRQN/QMIX及真实注入offset，矩阵组件不算完整方法。最近用户进一步要求至少一个完整忠实核心策略，允许仅为复现文献baseline训练。它覆盖前轮“本阶段不训练”的范围限制，未授权Stage6自己的RL或虚拟队列。

本轮选 **FDRS**：PDF p.5 §IV.A.2明确继承QMIX结构；Fig.2/Table I提供DRQN/mixer/hypernetwork及128/64/128维度，Eq.(6)–(12)定义观测、动作、奖励、TD目标，500 episode、1000 steps、16评估episode均有原文位置。QMIX作者PyMARL提供可查结构/默认值。FDRS控制解码后的gateway offset，可单独映射至现有CQF入口。Joint完整控制依赖CTU/NOMA/GF/GB，无法仅通过当前独占whole-TB资源ID换算忠实承载。没有同时重写两套学习方法，也没有增加baseline家族。

## 2. 两篇论文的复现条件比较

| 项目 | FDRS | Joint Flow |
|---|---|---|
| 原算法完整性 | Eq6–12/Algorithm1；有印刷/语义冲突 | AoS/CTU/CG/CMA-PPO主干；Eq20等读法不唯一 |
| 状态 | 当前decoded flow特征+自身分配Q；训练global state含各BS当前flow、sum Q、τ | 每帧collision/singleton/idle/成功/失败计数，绑定GF-CTU环境 |
| 动作 | Δ∈{-1,0,…,M−2}，实际注入offset | CG的CTU数/start/repetition/GB；含共享RB signature/codebook |
| reward | Eq8成功数、队列违规−10、结束+10；事件延迟结算未定义 | Eq17实际端到端成功流数；不能用ACK成功替代 |
| 网络 | Fig2/TableI/明确继承原QMIX；128/64/128可追溯 | 缺完整policy/value层数、宽度及若干update细节 |
| 超参数 | lr5e−4、γ.99、batch32、buffer5000、target200、εmin.05明确；其余有参考/假设 | lr.001、γ.9、clip.1、1000subframes明确；PPO epoch/batch/seed/部分CMA触发条件不足 |
| 训练流程 | Algorithm1主体有定义；while条件初始化即不可执行，clock/decision及recurrent replay未完全定义 | Algorithm4有主干；现存项目实现含GAE/global critic等语义读法与历史校准 |
| 官方权重 | 本轮未定位到可验证官方checkpoint | 两个本地.pt存在，但为本项目D6混合业务再训练，不是作者模型 |
| 官方源码 | 未定位FDRS作者代码；QMIX作者PyMARL是结构参考，身份不同 | 有项目复现代码，不是已证明的作者源码 |
| 环境映射 | gateway release接口可承载；源离散τ及CQF矩阵仍需解释 | CTU共RB/碰撞/NOMA/proactive repetition与G4独占资源/反馈重传有实质冲突 |
| adapter复杂度 | integer offset→延后同一CQF入队事件；所有比较方同权限 | 单纯index adapter不足；会改变协议/资源/动作含义 |
| 忠实风险 | 主要是Q方向/占用语义、reward及clock-step解释 | 资源行动失配、CMA-PPO参数/公式、项目非作者权重 |

Joint继续保留AoS组件及已有代码审查，不训练、不冒充完整Joint baseline。

## 3. 本地、原PDF和在线查证

- 进入时枚举workspace（含archive、reproduction、extensions）、Desktop文献、Downloads共2507路径；记录在`artifacts/stage5/core_fidelity/local_material_audit.json`。这是有边界的盘点，不能证明其他位置/作者未发布材料。
- 两份真实CMA checkpoint的metadata指向本项目D6校准、300episode、seed42等历史实验；未加载为FDRS或原作者Joint权重。
- 两篇PDF全文及关键页图像均核读。FDRS PDF无embedded文件；Joint的embedded文件只有`folder.joboptions`，是Adobe打印设置，不是supplement code。URI/附件记录已保存。
- 按标题、DOI、作者+方法、GitHub及机构来源搜索，未取得可验证的FDRS/Joint作者代码/权重。IEEE页面返回JS/robot验证，supplement未核实；GitHub搜索/API不可访问时记为未取得，不能写成“零结果”。检索范围/限制见`web_search_ledger.json`。
- [QMIX作者PyMARL](https://github.com/oxwhirl/pymarl)的RNNAgent、QMixer、qmix.yaml、default.yaml、QLearner已通过web核读，保存`references/web_primary_snapshots.txt`。直接下载受网络权限限制，单独失败记录保留；web核读成功与下载失败不混同。引用的是当日master内容快照，未取得固定commit，不声称精确作者FDRS运行版本。

## 4. Fidelity Matrix

| 组件 | 原文定义 | 本轮实现 | 完全一致？ | R20 adapter / 假设或差异 |
|---|---|---|---|---|
| state/observation | Eq6 f(route,size,deadline,k)+local Q；训练sum Q+当前各agent flow+τ | 1-link route、size1、deadline/(M*C)、成功重复索引k、1×8 Q；训练追加τ | 字段可追溯；数值编码未证明相同 | 原文未给归一化分母；1aNB特化；原k是成功重复序号；实现编码max(0,k-1)，首传0、retry1是归一化假设；gateway-only特征0明确诊断 |
| action | Eq7 −1或0…M−2 | 8个动作index→Δ=index−1 | 定义一致 | M=1ms/.125ms=8，非标准无线值；2ms诊断输入不扩窗 |
| reward | Eq8 | 成功计数−10违规+10结束 | 代数项一致，结算/信用分配未认证 | 用shared真实按期结果回填该decoded-flow action，最后action附结束项；不能证明等价原rt时钟 |
| model | Fig2/TableI，QMIX localDRQN、非负mixer | FC→ReLU→GRUCell128→head8；mixer64、hyper128，abs权重/ELU/stateV | family/维度一致 | 1-agent QMIX；agent ID、previous action与结构参考PyMARL；未声称复现原2BS实验 |
| update | Eq11–12 RMSProp，θ−目标max，γ.99 | MSE TD、target max、RMSProp；每200 gradient update同步 | TD主式一致；完整recipe条件化 | 无Double-Q替换；full-prefix重算、prefix detach、32 transition采样/整episode逐出；源replay/burn-in未明 |
| resource | Q抽象size units；原GF碰撞、K重复、TSN多跳 | 当前payload20byte映射1unit，1link/buffer1；无线仍G4 | 同一研究环境下适配，非原空口复现 | 不import legacy radio；不引入原CTU/NOMA资源；已有FIFO是共用无线环境，不称FDRS的UL算法 |
| timing | 源离散τ、额外decode/封装slot、Eq2 | 冻结G4 30720ticks/ms；入队t+Δ*C | 环境不同，未挪用Eq2替代G4 | phase保持，不提前UL、不压缩准备/解码、不额外再记源decode slot |
| queue | Eq3右乘T与τ+m文字冲突；Ω sending/receiving描述需解释 | A印刷右移；B语义左移；自身已分配窗口；service列Δ+1 | **未唯一闭合** | Δ+1对应R20 strict下一gate，含义为服务承诺列；源receiving/sending槽解释不等同已验证作者实现 |
| information | 当前本BS decoded flow、自身Q；训练global current state | immutable GatewayContext，只使用current flow和own allocations | 执行信息边界已测试 | 无future arrival/outcome/实际CQF未来状态；静态deadline可达bound未添加到neural feature |
| random process | 原Bernoulli arrivals、GF碰撞随机过程 | 同一预生成iid p=.1/per-packet-attempt outcomes | 是环境替换 | 不重采算法独立信道；A/B训练用同一dataset；不是原论文拥塞/碰撞趋势复现 |
| metrics | scheduled successfully arrived flows | shared实际交付/按期、全generated分母 | 新环境计量一致 | 拒绝/双败/失期/尾包均保留；无算法排名或URLLC证明 |

完整超参数和来源类型见`baselines/fdrs_reimplementation.json`。分为paper_explicit、reference_default、r20_adapter、reproduction_assumption，unknown单列；未知未伪装成“作者默认值”。网络/优化器设置参考PyMARL，并不意味着其SMAC训练环境被复用。

## 5. 可执行控制链与共同权限

`PaperFDRS DRQN(offset)` → `GatewayDecision` → `GatewayScheduledSimulator` → 原G4 CQF_ENQUEUE。无线阶段所有FDRS解释共用FIFO环境；EDF保留其sanity无线策略。对FIFO/EDF也开放同一个gateway context/decision入口，默认offset0；未给FDRS更多物理资源。

offset0原时刻入队；offset>0只安排`t+Δ*3840`入队，维持已有packet状态及整数事件链；−1显式未注入。非法ID/type/domain记invalid_action，显式UNDELIVERED，无代替动作。合法域但超期限的offset仍真实回放，记deadline_risk/晚交付，不裁到0。CQF buffer/gate/phase、radio outcomes、deadline比较及全生成分母完全委托G4。保持phase并不宣称已验证源τ对齐；这一映射是明确记录的环境适配。

FDRS的“allocated queue matrix”是原文策略本身的观测机制，不是本研究创新虚拟队列；本轮未加入长期债务、约束reward、未来RL state或自己的创新。

训练Torch隔离在根目录`baseline_training/`，以保持G4 stdlib kernel及既有保护文件字节不变。迁移工作区中的policy仅显式调用该optional runtime；不是隐藏/动态加载Torch绕过检查。外部runtime代码哈希另登记，不能拿既有G1 checker声称其已审查新神经算法。G5专项审查对该runtime单独验证。

## 6. 训练和回放证据

入口：

```
python -m baseline_training.train_fdrs
python -m r20_6g_tsn.experiments.run_core_baseline
python -m r20_6g_tsn.verification.stage5_core_cases
python -m r20_6g_tsn.verification.validate_stage5 --write-evidence
```

固定seed42、CPU单线程、deterministic Torch；每解释500episode、1000 **CQF clock slots** /episode，冻结业务给32生成包/episode；这与原文“1000 iteration steps”的一一对应未获证明，明确记录为假设。A/B各499 gradient updates、2次target同步、15862 decoded-flow decisions；各16独立预生成held-out episodes，只检验运行/计量，不报告性能优劣或收敛保证。

保存dataset、config、runtime、全部logs、initial/best/last checkpoints及SHA。部署last，不用测试结果挑checkpoint；best按训练episode return选，保存产生该score的update前网络，与last不同。optimizer/target/RNG已存，但replay和sampler未完整序列化，不支持精确中途续训；从固定seed42的初始状态完整重跑才是当前复现入口。

单流4ms间隔=32CQF周期，大于8列窗，下一decoded flow之前旧占用都退出；A/B的训练/权重因此相同，**不能用该相同结果解决原文方向歧义**。专项竞争窗口反例明确A/B不同；不为了区分它们改冻结业务或新增大规模随机实验。

冻结11个公平场景未修改：同profile/trace SHA、同原traffic/outcome、同UL/CQF，四种sanity/解释标签44回放；检查全分母、finalized、integer、非法动作、资源互斥和gateway causality。FIFO/EDF经新入口的全packet字段/原事件日志仍与旧adapter逐项相等。FDRS不要求被强制输出offset0；若其输出晚动作，失期是实测策略结果，不自动修复。

9个固定控制专项case及A/B窗口、future counterfactual共42检查。fixture用于证明adapter，不称为FDRS作者策略。未来包生成时间和未来TB结果改变时，当前学得policy输入及动作完全不变。37个新增独立测试覆盖结构/monotonic mixer、TD终止mask、gradient/target sync、状态编码及控制边界；全套共207项。完整新回归与G1～G4只读重查结果以`core_fidelity/prior_gate_recheck.json`、当前G5凭证为准。

## 7. G5不能由“能跑”自动变为true

本轮解决了**真实offset接口、DRQN/QMIX可执行策略、baseline自身训练与完整trace回放**。权重缺失已通过明确的本地重训处理；不再将“没有官方checkpoint”单独当作G5阻塞。

真正剩余是 **核心策略忠实性认证**，具体两组未闭合语义：

1. Eq3方向及Ω/queue占用的slot解释：A/B均保留，反例不同；R20 service-column映射有环境依据，但无法从现有作者材料唯一证明与原观测转移相同。
2. reward结算与clock/decision训练过程：Eq8代数项有来源，但现有异步事件环境采用retrospective flow-action credit；原Algorithm1/1000steps/τ=T如何结算未明确。归一化/序列回放等一般复现假设也单列，不能用训练无异常证明所有update semantics忠实。

这些会改变策略输入历史或折扣信用分配，是算法语义风险，不是仅index/tick换算。Joint路线的CTU/CG控制与冻结资源不兼容，也不能用AoS谓词补齐本门槛。当前FDRS登记`conditional paper_reimplementation`，不是原作者模型、不是faithful_migrated，更不是把surrogate自动算过G5。

闭合办法：取得作者代码/补充说明以核对上述语义；或提交显式研究设计变更、决定接受哪组复现解释及差异后重新审查。**本轮未作该设计变更，未降低验收条件。G1～G4有效，G5=false，不进入阶段6。**

## 8. 语义取证轮追加（2026-10-01）

前文§1–7是已冻结的实现/训练轮记录（207项测试、37新增），当前以[FDRS_FIDELITY_EVIDENCE.md](FDRS_FIDELITY_EVIDENCE.md)及[FDRS_REPRODUCIBILITY_LIMITATION.md](FDRS_REPRODUCIBILITY_LIMITATION.md)的证据级结论为准。文字τ+m要求左移可数学确定，但印刷Eq3右移及receiving/sending槽起点仍冲突。共享团队reward、决策t折扣是原文明确内容，不能继续全部标为未知。当前R1终止奖金回填在τ<T的动作状态，等价性未证；1000 iteration与1000CQF不能等同。A/B只分别与冲突片段相容，不是整套作者实现已认证。

未改算法/训练contract/权重，未继续训练；新增19独立语义测试，当前测试计数226，是否全通过见正式G5日志。原计划G5没有要求唯一作者代码/权重，现有认证条件要求语义闭合；需显式澄清接受勘误/clock假设的边界，本轮不更改门槛。完整paper-level conditional实现保留，certified=false、G5=false、Stage6禁止。
