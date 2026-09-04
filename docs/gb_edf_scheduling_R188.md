# R188 — GB 救援调度与网关注入的 deadline 感知机制（预注册 + 裁决）

> 状态（2026-09-04）：预注册已完成（探针 `tools/perturb_gb_edf_probe.py`
> docstring，全量运行前落盘），全量结果与裁决见 §4（运行后追加）。
> 上游：R142（保留率分解）→ R187（网关机制裁决，指向"5G GB 救援层
> EDF 重传调度"为存活杠杆）。本文档执行 R187 的裁决建议，并把机制
> 空间完整覆盖到网关服务顺序层（R187 只关闭了网关"准入"，未测
> "服务顺序"）。

## 1. 机制推导：保留率损失的两层自由度

R142 登记：heavy 场景 GB 增量保留率 PoH 15.5% / BeH 17.6%（论文隐含
~60%），主导死因为 rescued 流在 TSN 网关的 stale 淘汰（PoH 53.6% 的
gb-stage 流死于 stale：5083/9479）。R187 补充：网关 freshness 纪律
`gw_wait > 2` 流类型无关（ES/CL/LA 统一 3-slot 存活窗）。

失败族："救援预算花在无法穿过漏斗的流上"——但该命题在两层各有一个
**未测试的调度自由度**：

### L5G（R187 裁决建议层）：GB polling 选择顺序

生产实现（`mcg_gf_noma_v3.py::_process_gb_retransmission_shared`）：
`batch = eligible_pairs[:gb_capacity]`——按缓冲区顺序（CG 遍历 ×
flow_id）截断，**无任何 deadline 感知**。

V0 结构性前提（60sf 冒烟实测，非处理效应）：GB polling 容量**确实绑定**
——PoH 23.8% / BeH 49.2% 的 GB 调用中 eligible 超出容量（容量 4-12/CG，
eligible 均值 6.3/9.6，峰值 24）。容量绑定时，**哪些 eligible 流溢出**
是任意的（相对救援后存活前景而言）。

候选策略：
- **A1 EDF**（经典紧迫优先）：eligible 按绝对 deadline
  （gen_slot + D/slot）升序——救最紧的。
- **A2 SAVE**（可救优先）：eligible 按救援后 slack
  `slack_w = D_slots − L(T_retrans=1) − hop − proc − 1`（网关可容忍
  等待槽数）降序——救能活的。

### LGW（R187 未测层）：网关注入服务顺序

生产实现（`reproduction/fig910.py::_select_batch_unbiased`）：确定性
hash 随机选择——论文 L168-170 "order inconsequential" 在容量内成立，
**过载时语义为任意**。slot-2 堆积（R142：13.6 流/slot vs 服务 3/slot）
下，任意顺序把服务槽浪费在（a）即使现在服务也 deadline-miss 的流，
（b）slack 充裕的流——而 freshness 即将到期（gw_wait→2）的流 stale
死亡。

候选策略 **G1 f-EDF**（freshness-aware EDF 注入）：
- 到达即清除 deadline-不可行流（生产中它们同样死，且占 pending/服务槽）；
- 每槽按**有效到期** `min(gw_arrival+2, 最后可行槽)` 升序服务
  （tiebreak flow_id ≈ 年龄 ≈ 更早绝对 deadline，与 EDF 语义一致）。

理论依据：EDF 是单处理器实时调度的经典最优（最大化按时完成数）；
freshness 纪律统一 3-slot 窗使有效到期 = min(freshness, deadline)。
过载时任意顺序 vs EDF 的差 = 选择性死亡的可恢复部分。

## 2. 预注册设计（全量运行前落盘）

- **网格**：{poisson_heavy, beta_heavy} × seeds 42..46 × 300sf，
  calibration agent，R125+ 生产语义（r142 5G 阶段机制），`gp.seed_all`。
- **臂**：5G 层 A0 polling（生产）/ A1 EDF / A2 SAVE（eval-only
  overlay，agent 动作与 GF 实现跨臂逐位一致——per-subframe RNG 恢复 +
  观测跟随 A0）；网关层 G0 hash（生产，逐位自检）/ G1 f-EDF；叠加
  A2×G1；MCG 轨道在 G0/G1 下重放（配对增量分母）。
- **主指标**：gb 轨道绝对 e2e 成功数（aos_cqf）。次级：imp_5g /
  imp_e2e（配对网关策略下）/ 保留率 / gb-stage stale / gf-stage e2e。
- **判据 V0-V8**（5-seed 配对 t-95% CI，t_crit=2.776，全文见探针
  docstring）：V0 容量绑定前提；V1 A2>e2e 主判据；V2 A1 不超越 A2
  （方向预测：紧迫≠救援价值）；V3 A2 降 gb-stale；V4 A2 不伤 gf；
  V5 G1>e2e 主判据；V6 G1 降 gb-stale；V7 叠加可加性；V8 审计
  （G0 逐位自检、A0×G0 imp_e2e 落 R142 邻域 ±5pp、cqf≡aos_cqf）。

**诚实预期声明**：60sf 管线冒烟（seed 42，非判据样本）显示 G1 效果
大（e2e 984→1141，gb-stale 290→71）、A2 效果微弱（984→985）——全量
判据可能给出 V1 FAIL / V5 PASS 的不对称裁决。这正是预注册的意义：
若 A2（R187 原建议方向）证伪而 G1 成立，机制结论为"保留率损失的
可调度成分在网关注入顺序而非 5G 救援选择"。

## 3. 与现有登记的关系

- R187 §2.4 建议"5G GB 救援层 EDF 重传调度"——本探针 A1/A2 臂直接
  检验该建议（A1 = 字面 EDF；A2 = slack 变体），无论结果如何均为
  对 R187 裁决的闭环。
- R187 §1.1 "任何网关侧准入策略都无法拯救到站即死的流"针对**准入**
  （丢弃/放入），不覆盖**服务顺序**（同样到达的流谁先被注入）——
  G1 臂检验后者。
- R149（AoS 门 0/31k）+ R150（注入时刻门控 +0.02%）不受影响：G1
  不改准入、不改流量，只改过载时的服务顺序。

## 4. 全量结果与裁决（300sf × seeds 42..46 × 2 场景，2026-09-04）

证据：`logs/perturb_gb_edf_probe.json`（+ 运行日志
`logs/perturb_gb_edf_probe_run.log`；冒烟 `logs/perturb_gb_edf_probe_smoke.json`）。
全部 G0 重放逐位自检 PASS；cqf ≡ aos_cqf 全格成立（AoS 门空转，
与 R149 一致）；A0×G0 imp_e2e 10.77%/12.01% 落 R142 注册值
（9.04%/11.63% @1000sf）±5pp 邻域。

### 4.1 主表（gb 轨道，绝对 e2e 成功数，5-seed 均值）

| 场景 | A0×G0（生产） | A2×G0 | A0×G1（f-EDF） | G1−G0 配对差 |
|---|---|---|---|---|
| PoH | 4953.8 | 4947.8 | **5706.6** | **+752.8 [737.0, 768.6]** |
| BeH | 3700.6 | 3695.4 | **4151.6** | **+451.0 [431.5, 470.5]** |

| 场景 | imp_5g | imp_e2e G0→G1 | 保留率 G0→G1 | gb-stale G0→G1 |
|---|---|---|---|---|
| PoH | 59.3% | 10.8% → **19.6%** | 0.18 → **0.33** | 1533.6 → 452.0（−71%） |
| BeH | 66.9% | 12.0% → **20.1%** | 0.18 → **0.30** | 1285.6 → 661.6（−49%） |

MCG 基线轨道同样受益（PoH 4472→4771 +6.7%、stale 379→80；
BeH 3304→3456 +4.6%、stale 189→37）——f-EDF 是系统级网关策略，
非 GB 专属。

### 4.2 判据结果

- **V0 容量绑定前提 PASS**（PoH 22.2%、BeH 55.7% 的 GB 调用
  eligible>cap——5G 侧选择杠杆结构性存在）。
- **V1/V3/V4 FAIL（A2 SAVE 为零效果）**：e2e 差 −6.0 [−15.0, 3.0] /
  −5.2 [−14.2, 3.8]，gb-stale 差 CI 均跨 0，均值 ±5 流 / ~5000 流
  = 噪声级。**V2 PASS**（A1 ≤ A2，方向预测成立：紧迫优先不优于
  可救优先，两者皆零）。
- **V5/V6 PASS（G1 f-EDF 主判据）**：e2e +752.8 / +451.0（CI 均远
  排除 0），gb-stale −1081.6 / −624.0。
- **V7 FAIL（叠加无增益）**：stack−G1 = 0.0 [−5.6, 5.6] / −0.6
  [−11.1, 9.9]——A2 在 G1 之上零贡献，与 A2 零效果一致。
- **V8 PASS**（自检 + 邻域 + cqf≡aos 全过）。

### 4.3 裁决

1. **R187 建议方向（5G GB 救援选择 EDF/SAVE）诚实证伪**：尽管容量
   绑定 22-56%，eligible 池内重排选择对 e2e 无可测效果——"轮询浪费
   救援预算于救不活的流"在 5G 层不成立：eligible 流的存活前景同质，
   选择顺序改变的只是 RB round-robin 分配（±10 流 SIC 噪声级）。
   R187 §2.4 的机制假设修正：预算浪费不在"选谁 poll"，而在网关侧
   "谁先被注入"。
2. **网关注入顺序是存活的算法杠杆（f-EDF）**：freshness-aware EDF
   注入（有效到期 = min(gw_arrival+2, e2e deadline) 升序服务，
   tiebreak flow_id≈年龄）在两个 heavy 场景恢复 +15.2%/+12.2% 绝对
   e2e，gb-stale −71%/−49%，保留率 0.18→0.33/0.30，且 MCG 基线
   同步受益。**purge≈0、deadline_miss=0**：全部增益来自纯服务顺序
   （EDF 从不把服务槽花在救不活的流上——freshness 窗在 deadline
   之前到期）。
3. **对论文缺口的意义**：Fig.8 heavy e2e 增量缺口（PoH 10.8% vs
   论文 24.01%、BeH 12.0% vs 21.88%）被 f-EDF 关闭 **67%/82%**
   （→19.6%/20.1%）。R142 的"保留率压缩"机制精化：slot-2 堆积 ×
   hash 任意顺序的选择性死亡是主要可调度成分；论文 L168-170
   "order inconsequential"仅在容量内成立，过载时顺序即杠杆。
4. **gf 段代价（诚实记录）**：gb 轨道内 gf-stage 成功数 G1 下
   −328.8（PoH）——EDF 语义下更老的 gb 流（绝对 deadline 更早）
   优先；MCG 轨道（纯 gf）G1 下 gf +298.8——gf 牺牲仅是相对 gb
   竞争，非机制性伤害。tiebreak=flow_id（≈年龄）为预注册决定，
   EDF 一致。

### 4.4 下一步（创新采纳门，待用户决策）

f-EDF 注入已通过 eval-only 预注册验证，是 R187 裁决指向的算法级
创新的**存活实现**（且比 R187 原建议的 5G 层更强）。采纳路径：
生产集成（`_select_batch_unbiased` → EDF 注入，作为创新轨道的
bridge 机制，与 ABP 并列）、light 场景 + 1000sf 扩展、与 ABP 的
叠加交互（ABP 减 slot-0 堆积 → f-EDF 的过载恢复是否叠加）、
正文 C 系列 claim 措辞（"freshness-aware EDF bridge injection"）。
