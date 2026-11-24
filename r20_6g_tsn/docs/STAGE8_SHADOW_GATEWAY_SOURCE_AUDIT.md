# Stage8：R222影子网关来源审计（2026-10-03）

## 结论与证据身份

R222确实记录了条件性正结果；这不是已经证明“任何VQ在任何环境均有效”。原机制是**解码结果驱动的下游队列副本与丢弃reward shaping**，当前Z是**逐流代理违约债务**，两者没有相同的统计含义、更新时钟或控制空间。

原文件一律不修改。本轮冻结2857项旧文件哈希，新增证据位于 `artifacts/stage8_shadow_gateway/`。`legacy_audit.json` 保存来源哈希、原日志、缺失权重审计与纯队列类的独立执行结果。原论文的标准真实性、旧评估器的全局正确性均不由本轮重新认证。

## 来源路径与调用链

主脚本：`extensions/legacy_5g/tools/r222_gateway_vq_shaping_probe.py`，`_VirtualGateway`与`_install_shaping`。

环境/配置调用链：R222 → `perturb_p1b_retrain_budget.py`（R175） → `perturb_p1b_agent_budget_regate.py`（R174） → `d13_e2e_agent_gate.py` → `perturb_d6_mixed_retrain.py`（D6）。D6的`build_sim`使用paper_public加已登记calibration参数和paper_dynamic_repetition动作投影；R175更换为budget_constant、stagger的流生成器。算法后端为 `reproduction/core/cmappo_v3.py`，底层reward为 `reproduction/core/simulation_v4.py`。

日志：`artifacts/legacy_5g/logs/r222_gateway_vq_shaping_probe.json`（full）。本地未找到其R221 A0、R222 A1/A2的`.pt`与metadata文件；脚本中的保存路径不是现存权重。**本轮不能声称完成旧模型重新加载回放。**

## 旧机制逐项还原

| 项目 | 原代码事实 |
|---|---|
| 输入 | 本subframe的flows、已处理的results_5g；仅success结果，按flow取最小latency_slots |
| 到达 | `round(generation_time / .125 ms) + latency_slots`；以flow为单位，不是当前固定20 byte packet |
| 服务 | 每125 μs slot最多C=3个flow；T_frame=8；holding cap=24 |
| 丢弃 | 入队后先截cap，再丢弃等待大于W=2 slot的项；`waste=cap+stale` |
| 服务次序 | 按flow_id和当前slot的确定性hash升序选择，非FIFO，不采样随机数 |
| 状态 | future/pending/clock跨subframe保留；episode reset清空 |
| reward | `r' = raw − λ × waste_sf`，λ=.5/1；每subframe将影子网关推进8个slot |
| raw语义 | paper_e2e_deadline中的理论可达/可服务计数；`require_actual_delivery=False`，与现有G6真实新增按期交付reward不同 |
| 结算时刻 | 原reward hook拿到本批已解码结果之后；并非在动作前读取未来成功标签 |
| 动作影响 | `{N_CTU,N_r,N_GB}`影响每批解码流数和时延分布，故可改变下游burst直方图 |
| 当前G1适配 | 原批处理结果可见时间不能当作当前UE已收到ACK的时间；当前影子账本必须等待返回ACK/NACK |

该队列副本属于shadow gateway state，不自动满足Lyapunov约束债务递推。R223的队列单调/Lipschitz讨论有到达、服务和初始状态条件，也不证明当前端到端deadline约束或长期稳定性。不能将旧文件中比例推断直接升级为理论保证。

### 小型源码核验

只从AST提取旧 `_VirtualGateway` 类，不导入旧训练runtime：slot0注入30个flow，cap24先丢6个，slot0–2共服务9个，slot3剩15个因等待>2被丢；推进8slot总waste=21。其作用对应流量超额和新鲜性窗口，而非历史失期计数器。

## 旧实验条件与数值

训练seed42；heavy_beta；phi=.75；budget_constant、stagger；150 episode ×500 subframe；update_interval50、early_stop0、eval_window50。A0复用R221同配方模型，A1/A2分别重训；每单元5次配对评估×300subframe，deterministic policy。

每agent状态21维（原20维四步历史计数+1个periodic schedule feature）；4 agent、两层hidden128。后端默认gamma=.9、clip=.1、lr=.001、batch32、epoch10、GAE=.95、entropy=.01，默认global critic与GAE及条件学习率下降是已经记录的工程轨选择，不能称为论文所有细节的官方实现。

| phi=.75 aligned | A0 | A1 (λ=.5) | A2 (λ=1) |
|---|---:|---:|---:|
| 平均e2e数 | 3573.2 | 3667.0 | 3683.0 |
| 配对增量 | — | +93.8 | +109.8 |
| 相对增幅 | — | 2.625% | 3.073% |
| 日志95%配对区间 | — | [75.82,111.78] | [84.16,135.44] |
| 训练shaping调用 | — | 75000 | 75000 |
| 累计shadow waste | 未记录 | 103116 | 73690 |

这证明该单训练seed、特定旧环境和reward hook下存在条件性收益。它没有分开“预测内容”和“任意shaping”的贡献，没有当前action/容量控制，也不证明跨训练seed稳定增量。phi0 anchor下A1从3258.6降至3077.2（−5.57%），已是“不普遍有效”的反例。旧FIFO代理曾产生不同waste，亦说明服务次序对该信号高度敏感。

## 必须保留的纠正：R224 sigma

旧受保护 `STAGE8_RETRY_RESERVE_RESULTS.md` 将sigma=0称为“无误差”；该词不准确。复读 `r224_regime_sweep_probe.py`，**sigma是未计入影子到达的份额 x/(a+x)，不是无线误码、观测误差或时钟误差**。本文件正式补充纠正，旧报告与验收哈希保持原样。

`r224_aggregate.json`对训练seed42–46聚合：sigma0的增量均值+24.64，seed层95%区间[-53.425,102.705]含0；sigma.25的区间[7.770,78.070]为正。这是影子到达覆盖及相应流量组成条件下的证据，不能宣称“无误差下VQ无效”或“加噪声使VQ有效”。不同覆盖率也不自动等于同一因果负载条件。

## 可迁移与须删除的部分

可迁移：影子状态与真实网关分离、已知到达/反馈驱动、确定性服务规则、reset/跨step保留、显式drop及deadline risk、对同一冻结动作比较reward。

须删除/替换：浮点slot rounding、3flow/slot与24flow cap、W=2 stale规则、hash服务次序、批量成功结果提前可见、CG资源及重复动作、旧raw reward。当前必须使用30720ticks/ms、严格CQF周期准入、buffer/gate=1、100Mbps、whole-TB≤1packet、返回ACK时钟与真实交付基础reward。

**来源分类：**旧实现/日志=legacy implementation evidence；本轮影子风险定义与单位诊断系数=research assumption/prototype；公开G2/G3时序条件继续按原登记，不把shadow设计写成3GPP标准机制。
