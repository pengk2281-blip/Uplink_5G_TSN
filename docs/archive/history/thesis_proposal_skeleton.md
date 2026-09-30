# 研究生学位论文开题报告（骨架稿 v1）

> ⚠️ **本 v1 已作废（2026-09-10），仅作历史留档，请勿用于开题/答辩。**
> 原因：本稿写于 R170 负载守恒审计之前，其主线"周期特征 CMA-PPO 为第三创新点
> （D6 恢复 65.2%/41.7%、D7-B 104.7%/62.5%）"及 45–58%、80.7/49.9 等数字均为
> 旧生成器（audit-before，含 +6.4%~+25% 负载漂移）结果；守恒重测后学习层增量
> ≤+4.3%、纯周期 Poisson 转负 −12.4%，已降级为消融项。
> **请改用 `history/thesis_proposal_skeleton_v2.md`（最终叙事版）**；旧→新逐条映射见
> `proposal_material_consistency_checklist.md`，外部新颖性论证见
> `novelty_delta_literature_map.md`。

> **性质**：骨架 + 素材索引稿。核心叙事与数据以
> `docs/design/legacy_5g/paper_innovation_roadmap.md`（rev3, 2026-09-02）为纲，配套复现项目
> （IEEE TCCN 2026 论文复现 + 扰动实验 R153-R161 / D5-D8）为证据。
> **使用方式**：`【】`内为必填占位；章节顺序与字数按学院模板调整；答辩前按 §10 清单逐项核对。
> 本稿主体不依赖实验结果即可撰写（开题=研究计划）；扰动与机制/策略证据已按
> R153-R161 登记回填（§3.2/§3.3/§10.1，D6/D7-B 判词 2026-09-03 更新）。

---

## 0. 封面与基本信息（按学院模板填写）

| 项目 | 内容 |
|---|---|
| 论文题目（候选 1） | 【】面向混合周期与事件驱动的 5G-TSN 上行免授权调度研究 |
| 论文题目（候选 2） | 【】流量结构感知的 5G-TSN 上行确定性传输调度研究 |
| 英文题目 | Traffic-Structure-Aware Grant-Free Scheduling for the Uplink of 5G-TSN under Mixed Periodic and Event-Driven Traffic |
| 研究生 | 【姓名】 |
| 学号 | 【学号】 |
| 专业 / 方向 | 【如：信息与通信工程 / 无线通信】 |
| 指导教师 | 【导师】 |
| 学院 | 【学院】 |
| 提交日期 | 【开题日期】 |

> 主线选题依据：roadmap §5.2（D4 选向）与 §7 主线选项 1；标题可在开题前与导师敲定，候选 2 更贴近工程叙事，
> 候选 1 更贴近科学问题叙事。

---

## 1. 选题背景与研究意义

### 1.1 研究背景

- **工业物联网（IIoT）**：第四次工业革命的核心，特征是海量传感器/执行器与决策控制
  器之间的**时间敏感数据流**（秒级/毫秒级截止时间）。代表性业务：闭环控制
  （2 ms）、紧急停机（1 ms）、液位报警（5 ms）。
- **5G-TSN 融合**：无线 5G（灵活接入但不确定）与有线 TSN（确定性转发）结合，是
  工业无线化的关键使能技术；3GPP R16 提出 5G-TSN 集成，R17 将 5G 定义为 TSN
  的"透明网桥"，通过 TSN 翻译器（TT）实现流量控制。
- **技术组成（复现对象，IEEE TCCN 2026）**：
  1. GF-NOMA 上行接入：MCG（多配置授权）与 SCG，64 CTU / 4 RB / 60 kHz；
  2. GB 重传机制：失败流经保留 CTU 单次轮询重传（受 deadline 约束）；
  3. SIC 串行干扰消除解码（SINR ≥ −3 dB）；
  4. CMA-PPO 多智能体强化学习（每 CG 一个 agent，CTDE 架构）；
  5. TSN 侧 AoS（同步年龄）门控 + CQF 乒乓转发；
  6. 流量模型：Beta/Poisson 事件到达，light=1 万 / heavy=5 万设备。

### 1.2 现实需求与现有不足（问题的由来）

- TSN 面向的工业场景**本质上是确定性周期负载**（控制周期固定，如 1/2/5 ms），
  而现有 5G-TSN 联合调度研究（含复现对象）**只建模了事件触发流**；
- 我们已在完整复现基础上，用"扰动实验"系统量化了这一缺口（见 §3、§4）：
  **混合周期+事件流在重负载下导致基站解码成功流数（bs_decoded，含 GB 重传）退化
  45–58%**（heavy @φ=0.75）；
- 归因（R156）：当前 CMA-PPO 观测仅为每 CG 的 CTU 计数统计，**无法区分
  "周期突发集中在固定时隙"与"事件突发"**，策略缺乏流量结构感知能力。

### 1.3 研究意义

- **理论意义**：回答"免授权随机接入调度器在混合流量结构下为何失效、如何修复"，
  将"流量结构感知"引入 5G-TSN 联合调度建模；
- **应用意义**：为工业确定性网络（5G+TSN）在真实周期负载下的资源配置提供可验证
  的机制与算法方案；
- **方法论意义**：形成"完整复现 → 扰动定位失效 → 归因 → 分层修复 → 预注册验证"
  的可复现研究范式（本课题全部数据可溯源）。

---

## 2. 国内外研究现状及分析

> 组织建议：按技术层次分四段综述，最后一段做"述评"并引出本文空白。
> 参考文献初稿见 §9；引用时用 [编号] 标注。

### 2.1 5G-TSN 融合架构与确定性传输

- 3GPP R16/R17：5G-TSN 集成、透明网桥、TT 转换器；
- IEEE TSN 标准族：CQF、TAS、PSFP（802.1Qci）、802.1AS 时钟同步；
- 现状：5G 侧时延不确定 vs TSN 确定性转发之间的**调度分辨率错配**是核心难点。

### 2.2 无线接入侧：免授权 / NOMA / 配置授权演进

- GF（免授权）低时延但易碰撞；K-repetition 提高可靠性；
- NOMA/CTU：同一时频资源上叠加码域资源，提升海量接入容量；
- 3GPP R15 单 CG 需等下一子帧 → R16 MCG 多起始偏移降低等待时延；
- 相关工作局限：多数仅限 5G 网络内部，未联合 TSN 侧。

### 2.3 有线侧：TSN 调度与信息新鲜度

- CQF 乒乓队列免预配置；PSFP 门控/流过滤/计量；
- AoI/AoS 等新鲜度指标用于调度决策；
- 现状：AoS 等指标多在广播/单网场景研究，**未与 5G 上行多址接入联合设计**。

### 2.4 智能调度：强化学习 / 多智能体

- DQN/PPO、MARL（CTDE）、CMA-DDQN/CMA-PPO 用于无线资源调度；
- 现有工作多为"纯事件流"或"纯周期流"单一分布训练；
- 现状：**混合流量结构下的可迁移性/观测设计缺少系统研究**。

### 2.5 现状述评（→ 引出研究内容）

1. 缺"全链路联合"：多数工作只管 5G 侧或只管 TSN 侧（复现对象首次做联合，仍有缺口）；
2. 缺"流量结构感知"：事件流假设掩盖了周期负载下的资源错配（本课题主攻）；
3. 缺"链路级鲁棒性"：无线衰落/遮挡下的可靠性依赖 GF 首传+GB 重传；本课题对
   GF+GB 跨阶段合并分集与 GB 资格扩展做系统探索（R164-R166，负结果收口），
   归因到资格门/容量结构，作为 future work 留口。

---

## 3. 已完成工作基础（作为可行性的核心证据）

> 开题报告的差异化优势：**不是零起点，已完成完整复现与问题定位**。

### 3.1 完整复现（IEEE TCCN 2026）

- 全部图表 Fig.5-12、双轨（calibration/fidelity）、verify 锚点、确定性训练
  （seed=42，R136 起逐位可复现）；
- verify 锚点表（生产结果）：

| 场景 | 指标 | 复现值 | 论文值 | 状态 |
|---|---|---|---|---|
| beta_light | 峰值提升 | 13.09% | 13.71% | PASS |
| beta_heavy | 峰值提升 | 110.56% | ~100%（定性） | PASS |
| poisson_light | 总体提升 | 7.19% | 8.68% | PASS |
| poisson_heavy | 总体提升 | 47.29% | 40.13% | WARN（+7.16pp，唯一硬差距） |

### 3.2 扰动实验定位问题（"用找不用想"）

| 扰动 | 结果 | 结论 |
|---|---|---|
| D 跨规模（R153） | light↔heavy 交叉 \|δ\|≤3.29% | 无信号，方向关闭 |
| B 遮挡（R154） | 3 dB 掉 ~21–23%，12 dB 掉 ~71–72% | 链路层悬崖：SINR 失败主导；GB 增益比例保持但绝对可靠性崩塌（GB 成功率 40→11%） |
| C 混合周期+事件流（R155/R156） | heavy @φ=0.75 掉 45–58%；agent 与 static 同步下跌 | **策略层主因：不识别周期结构** |

### 3.3 修复方向的分层验证进展

- **机制上界（D5/R157，已完成）**：不改变策略，仅用"周期感知的 static MCG 配置
  （stagger 错峰 + realloc 预算倾斜）"可恢复损失的 **80.7%（heavy_beta）/ 49.9%
  （heavy_poisson）** → 天花板真实存在；
- **策略增强（D6，预注册实验，已完成 300ep 全量，R158）**：观测加入 1 维
  "周期调度特征"（20→21 维）并在混合流上重训（无 stagger，slot-0 集中最坏情形）；
  300ep 正式判词：heavy_beta recovery **+65.2%**（gb 4557，阈值 40.4%）、
  heavy_poisson **+41.7%**（gb 4796 ≥ ~4096，阈值 25.0%），双场景
  story-confirmed；control（R136 生产 agent 同环境）仅 +12.4%/+1.9%
  （≈ R156 已知 agent 负载适配优势水平）→ 净增益以"相对 control 增量"表述
  （+52.8pp/+39.8pp），归因干净；
- **机制×策略叠加（D7，已完成，R159/R161）**：D7-A 探明 realloc 静态机制在
  agent 轨不生效（每子帧被 N_CTU 动作覆盖），唯一有效机制通道 = stagger
  （flow-generator 层周期错峰）；D7-B stagger-aware 特征 agent 300ep×2 重训：
  heavy_beta recovery **+104.7%**（gb 5524，反超事件流基线 5409）、heavy_poisson
  **+62.5%**（gb 5665），双场景均超 D5 静态 SRp 上界（4937/5139）；control
  （stagger 环境）+62.0%/+27.7% → 机制单独已恢复主要损失，特征 agent 在机制
  之上再增 +42.7pp/+34.8pp（策略显著增量）；**论文主方案定型 = 周期错峰
  （stagger）场景前提 + 周期特征 CMA-PPO**，D6 无机制结果保留为"slot-0 最坏
  情形鲁棒性"证据；
- **φ 感知自适应选择（P0-1/R167，E4 闭合解，无新训练）**：单一 D7-B agent 在 φ=0 纯事件流区
  劣于生产 agent（β −15.8% / P −27%，混合流重训的分布覆盖缺口）；可部署阈值规则
  "φ<0.5 用机制+生产 agent(ctrl_stg)、φ≥0.5 用 D7-B" 在两场景均达到逐 φ oracle 上界
  （+5.5%/+12.1% vs always-d7b，余量 0.0%），且 φ=0 自动回退生产 agent（ctrl_stg@0≡ctrl@0）——
  最终方案闭环 = "流量结构感知机制+算法" × "φ 感知选择"，零回归。
- **端到端门（P0-2/R168，2026-09-03）**：主判词全部升级为 5G→TSN 双口径——φ=0.75 下
  D7-B 相对生产 agent 的 e2e（网关调度后）绝对增量 +26.9%/+26.0% 显著为正，e2e 增量
  保留率 38.7%/32.1%（= 生产 heavy 轨 r142 16-18% 的 ~2 倍），stagger 机制在 TSN 段无
  翻负、φ=0 回退与 φ=0.5 公平重训在 e2e 口径下成立；淘汰几乎全为 stale → TSN 网关
  容量/时序是下一步联合调度入口。

---

## 4. 研究目标、研究内容与关键问题

### 4.1 总体目标

针对 5G-TSN 上行在**周期流与事件流混合负载**下的确定性传输退化问题，研究
**流量结构感知的免授权调度**：从机制层（周期预留式 MCG/CTU 配置）与策略层
（周期特征入观测的 CMA-PPO 重训）双层修复，并以"遮挡鲁棒性系统探索（预注册试错）+ 可复现基准"作为鲁棒性与方法学支撑，
最终形成"机制+算法+验证"完整的联合调度方案。

### 4.2 研究内容

- **RC1（已完成）**：复现基准与"失配地图"构建——完整复现 IEEE TCCN 2026 方案，
  以扰动实验系统刻画三类失配（跨规模/遮挡/混合流）并归因到层；
- **RC2（机制层）**：周期预留式 MCG/CTU 配置——按周期流时隙结构错峰分布
  （stagger）与预算再分配（realloc），形成可解释的机制修复（D5 已验证上界）；
- **RC3（策略层）**：周期感知 CMA-PPO——把"本 CG 预期周期到达量"作为显式特征
  注入观测，混合流重训，验证策略能否捕获机制上界（D6 预注册判定）；
- **RC4（鲁棒性探索，负结果，已完成）**：遮挡下 GF+GB 跨阶段合并分集（chase，
  R164/R165）与 GB 资格扩展（R166）两条修复路径的预注册试错：identity 全 PASS
  但判词 FAIL（collision_only 资格门致 chase 无干净入口；SINR 失败弱流放行挤占
  容量）→ 产出结构根因与 future work（条件式资格 / LLR 软合并 / 3GPP 阻塞建模）；
- **RC5（验证）**：全场景对比 + 消融（φ 扫描 × 场景矩阵）+ verify 锚点复核。

### 4.3 拟解决的关键问题

- KQ1：混合流量下 CMA-PPO 失效的根因究竟在**观测**还是**训练分布**？（R156 已答：
  观测信息缺失为主，训练分布缺失为辅——两者共同构成"看不见周期结构"）
- KQ2：机制上界（D5）能否被策略层有效捕获？捕获率下限如何设定？
  （预注册：≥50% 机制恢复率 = 训练故事成立）
- KQ3（已试错，R164-R166）：遮挡可靠性崩塌能否在不改调度语义下修复？答：chase
  与资格扩展均未达标——根因 = collision_only 资格门 + 弱流容量稀释；修复需改
  资格/合并口径，超出评估侧边界，留 future work；

### 4.4 预期创新点

1. **问题发现**：首次系统量化"周期流+事件流混合"对 5G-TSN 上行免授权调度的
   失配（重负载退化 45–58%），并归因到观测层与机制层；
2. **机制创新**：周期预留式 MCG 配置（stagger+realloc），以静态可解释机制
   证明修复天花板；
3. **算法创新**：周期特征入观测的 CMA-PPO（观测 21 维 + 混合流重训 + 预注册判定），
   把流量结构感知能力注入多智能体策略；
4. **鲁棒性研究（负结果 + 方法学）**：遮挡修复两条路径的预注册试错与结构根因
  归因（R164-R166），配套确定性训练 + 双轨 + 参数推断校准的可复现基准协议；

---

## 5. 技术路线与研究方法

### 5.1 总体逻辑链

> 复现 → 扰动找洞 → 归因到层 → 机制修复（验证天花板）→ 策略修复（捕获天花板）
> → 鲁棒性探索（负结果收口）→ 全场景验证。该链条直接取材 roadmap §2/§4/§5。

```mermaid
flowchart LR
    A["① 完整复现<br/>Fig.5-12 + verify 锚点"] --> B["② 扰动找洞<br/>B遮挡 / C混合流 / D跨规模"]
    B --> C["③ 归因到层<br/>R156: 观测无周期结构信息"]
    C --> D["④ 机制修复 D5<br/>stagger+realloc 上界 80.7%/49.9%"]
    D --> E["⑤ 策略修复 D6<br/>周期特征入观测 + 混合流重训"]
    E --> F["⑥ 鲁棒性探索<br/>chase/资格扩展（负结果收口）"]
    F --> G["⑦ 全场景验证+消融<br/>φ扫描 × 场景矩阵"]
```

### 5.2 研究环境与方法

- **仿真平台**：基于复现项目的 Python 管线（system_model_v3 / mcg_gf_noma_v3 /
  cmappo_v3 / simulation_v4）；
- **场景与参数**：1 km 小区、μ=2（60 kHz）、7 符号 mini-slot、4 RB / 64 CTU、
  4 CG/4 agent、SINR 阈值 −3 dB、TSN 7 交换机、Q_size=3、无缓存；
  轻/重负载 = 1 万/5 万设备；Beta（α=3, β=4）与 Poisson 到达；
  周期流周期 {1,2,5} 子帧（对应 ES/CL/LA），混合比例 φ=0/0.25/0.5/0.75；
- **混合流构造（预算守恒）**：周期设备数 n=φ·M·avg_period/T_sub，周期流固定
  slot-0 生成，事件流按 (1−φ) 缩放；
- **恢复率定义（跨 D5/D6 统一）**：
  `rec = (gb − gb_base)/(gb_φ0 − gb_base)×100%`；
- **对比基线**：生产事件流训练 agent、static 配置（含 SRp 机制配置）、
  MCG-GF-NOMA / SCG-GF-NOMA / CQF（沿用论文基线体系）；
- **预注册纪律**：每个实验先写判定阈值再跑；seed=42 + `-X utf8`；所有实验走
  探针/独立 pkl/独立 artifacts/legacy_5g/models，不触碰生产结果。

### 5.3 预期实验矩阵（答辩可展示的图表清单）

| # | 实验 | 预期图表 | 状态 |
|---|---|---|---|
| E1 | 扰动失配地图（B/C/D） | 遮挡 dB、φ、规模 → 性能退化图 | 已完成 |
| E2 | 机制上界（D5 SRp 组合扫描） | stagger×realloc×partition 恢复率矩阵 | 已完成 |
| E3 | 策略增强（D6 重训 + 对照） | D6-agent vs static vs 生产 agent 恢复率 | 已完成（300ep 双场景 story-confirmed） |
| E4 | 消融：φ 扫描 × 场景矩阵 | 混合比例 → e2e 成功流数 | 已完成（R162，φ∈{0,.25,.5,.75,1}×2 场景×6 列） |
| E5 | 合并分集原型（遮挡下） | 遮挡 dB → 成功率（带/不带分集） | Smoke/α 已跑：identity PASS，H1/H2 FAIL（R164/R165） |
| E6 | verify 锚点复核 | 与原论文 4 锚点对比 | 已完成（R163，pkl 逐位 0.00pp） |

---

## 6. 可行性分析

### 6.1 已具备条件

- 完整复现管线 + 生产结果/模型 + verify 锚点（§3.1）——**非零起点**；
- 核心创新方向已通过扰动证据（R153-R156）与机制上界（D5）验证，**选题风险已
  大幅前移**；
- 数据与日志全程留档（artifacts/legacy_5g/logs/、artifacts/legacy_5g/models/ 备份回滚机制、assumptions.py 登记册）。

### 6.2 风险与对策

| 风险 | 对策 |
|---|---|
| D6 poisson 恢复率不足 25% 阈值 | 未触发（+41.7% > 25%）；若不满足则判 partial/weak：退回"机制层为主、策略层为辅"叙事（D5 上界已证） |
| D6 对照组因 R136 模型清理缺失 | D9-D12 补事件流训练 control，保证公平对比 |
| 论文内部张力（如 Fig.8 AoS≡CQF） | 采用"事实表述"措辞（roadmap §8.4），作为 motivation 而非攻击点 |
| PoH +7.16pp | 定位为"复现的 GB 更有效"的方向性偏差，用于 Beta 高峰资源可优化叙事 |
| 算力有限 | 预算表见 §6.3；每模型 ~1 h，按 2 模型/轮预留 |

### 6.3 算力与时间预算

| 任务 | 预算 |
|---|---|
| 机制上界探针（周期感知 static 配置） | 半天（已完成） |
| 混合流重训（2 模型） | 已完成：D6 300ep ~4 h + D7-B stagger 300ep ~4 h |
| 扰动 A 补充（可选） | 3–4 h（需先预注册判据） |
| 训练级实验 | ~1 h/模型，按 2 模型/轮预留 |

---

## 7. 研究计划与进度安排

> 将 roadmap §5.2 的 D1-D14 映射到本学期月份（示例：2026-09 至 2027-01，按学院
> 时间节点调整）。答辩时间点前保证"扰动数据+机制上界+D6 判词"齐全。

| 阶段 | 时间 | 内容 | 里程碑产出 |
|---|---|---|---|
| 阶段 0 | 已完成 | 复现 + verify + 扰动 D1-D4 + 选向 | 失配地图 + 选向结论（roadmap §0） |
| 阶段 1 | 【本月】 | 机制上界 D5 + 策略增强 D6 + 周期预留式 MCG 二级修复 | D5/D6 判词；修复增益曲线 |
| 阶段 2 | 本月（2026-09） | 全场景对比 + φ 消融 + verify 复核（E4/E6 已完成，R162/R163）；φ=0.5 公平重训 + 合并分集原型 | E4-E6 图表 + regime 边界曲线 |
| 阶段 3 | 【次月】 | 论文初稿（Intro/Motivation 取材 §3-§4）+ 组会汇报 | 论文框架 |
| 阶段 4 | 【期末前】 | 论文完善、投稿准备、开题报告定稿 | 可投稿稿件 |

---

## 8. 预期成果

1. 学术论文 1 篇（目标：IEEE 期刊/会议，如 TCCN 同档或 ICC/Globecom 先行）；
2. 可复现开源代码（确定性训练 + 探针 + 预注册协议，作为方法学贡献）；
3. 扰动数据集与"失配地图"（支撑论文 Intro/Motivation 的可复用数据资产）。

---

## 9. 参考文献（初稿，按学院格式规范整理）

> 以下为起步清单（源自复现对象论文的引用体系 + 本项目证据文件）；答辩前补齐
> 近三年混合流量/MARL 相关文献 5-10 篇，并按学院格式（如 GB/T 7714 或 IEEE）
> 统一编号。

[1] A. Nasrallah et al., "Ultra-low latency (ULL) networks: The IEEE TSN and IETF DetNet standards and related 5G ULL research," IEEE Commun. Surveys Tuts., 2018.
[2] A. Mahmood et al., "Industrial IoT in 5G-and-beyond networks: Vision, architecture, and design trends," IEEE Trans. Ind. Informat., 2022.
[3] J. Farkas, L. L. Bello, C. Gunther, "Time-sensitive networking standards," IEEE Commun. Stand. Mag., 2018.
[4] Z. Satka et al., "A comprehensive systematic review of integration of time sensitive networking and 5G communication," J. Syst. Archit., 2023.
[5] 3GPP, "5G NR physical layer procedures for data," TS 38.214.
[6] Y. Liu et al., "Analyzing grant-free access for URLLC service," IEEE J. Sel. Areas Commun., 2020.
[7] M. B. Shahab et al., "Grant-free non-orthogonal multiple access for IoT: A survey," IEEE Commun. Surveys Tuts., 2020.
[8] T. K. Le, U. Salim, F. Kaltenberger, "An overview of physical layer design for ultra-reliable low-latency communications in 3GPP releases 15, 16, and 17," IEEE Access, 2020.
[9] S. Parkvall et al., "NR: The new 5G radio access technology," IEEE Commun. Stand. Mag., 2017.
[10] IEEE 802.1Qci-2017, "Per-Stream Filtering and Policing."
[11] J. Yan et al., "Injection time planning: Making CQF practical in time-sensitive networking," IEEE INFOCOM, 2020.
[12] H. Tang et al., "Scheduling to minimize age of synchronization in wireless broadcast networks with random updates," IEEE Trans. Wireless Commun., 2020.
[13] C. Yu et al., "The surprising effectiveness of PPO in cooperative multi-agent games," NeurIPS, 2022.
[14] J. Zhao et al., "A joint flow scheduling scheme for the uplink of 5G-TSN in industrial Internet of Things systems," IEEE Trans. Cogn. Commun. Netw., 2026. DOI: 10.1109/TCCN.2025.3583193（复现对象）
[15] 【复现项目自研文档】paper_innovation_roadmap.md（rev3）——扰动证据与选向依据
[16] 【近三年补充文献，待检索】

---

## 10. 附录

### 10.1 答辩关键数字速查表（预演用）

| 数字 | 含义 |
|---|---|
| 45–58%（heavy @φ=0.75） | 混合流导致的性能退化幅度（R155，bs_decoded 解码成功流数） |
| 80.7% / 49.9% | D5 机制上界恢复率（beta/poisson，SRp 配置） |
| 40.4% / 25.0% | D6 策略恢复率判定阈值（=上界的一半） |
| 65.2% / 41.7% | D6 正式判词恢复率（无 stagger 300ep，beta/poisson；双场景 story-confirmed） |
| +52.8pp / +39.8pp | D6 净增益 = 相对 control 增量（control +12.4%/+1.9% = agent 固有负载适配优势） |
| 104.7% / 62.5% | D7-B 主方案恢复率（stagger×特征 agent 300ep；gb 5524/5665，均超 D5 上界 4937/5139） |
| +62.0% / +27.7% | D7-B control（stagger 环境）：机制单独修复水平；agent 叠加 +42.7pp/+34.8pp |
| 5524/5665 vs 4937/5139 | E4/R162：D7-B ≥ SRp 于崩塌区（φ=0.75 复核）；φ=1.0 d7b 4483/4374 vs SRp 3299/3413 |
| regime 边界 | E4/R162：φ=0 纯事件区生产 agent（5830/7789）或 SRp 更优——主方案优势限于周期崩塌区 |
| 13.09/110.56/7.19/47.29 | E6/R163 锚点复核：与生产 pkl 逐位 0.00pp（BeL/BeH/PoL/PoH） |
| +7.16pp | PoH 唯一硬差距（定位：GB 更有效的方向性偏差，R163 复核维持） |
| 0/31k | Fig.8 AoS 门控准入门淘汰数（论文内部张力，R149-R151） |

### 10.2 关键概念速览（答辩自检）

- MCG/SCG、GF/GB、CTU、SIC、AoS、CQF、PSFP、CMA-PPO、CTDE、预注册、
  stagger/realloc/partition、恢复率公式、φ 混合比例。

### 10.3 登记号索引（供"实验严谨性"问答引用）

R153（D 关闭）/ R154（B 悬崖）/ R155+R156（C 失配+归因）/ R157=D5（机制上界）/
D6（策略增强）/ R149-R151（AoS 空转收口）/ R142（网关价值准入，讨论备选）/
R136（确定性训练）/ R146（论文内部矛盾归因）。

### 10.4 答辩前核对清单

- [ ] 【】开题题目与导师最终确认一致
- [ ] 学院模板章节/字数/封面信息替换占位符
- [ ] 文献补齐近三年 5-10 篇并按格式统一
- [x] D6/D7-B 判词回填 §3.3 与 §10.1（65.2%/41.7% + 104.7%/62.5%，2026-09-03）
- [x] E4/E6 完成（R162/R163，2026-09-03）：φ 全矩阵消融 + 四锚点逐位复核
- [ ] 技术路线图与 §5.3 实验矩阵一致
- [ ] 预演 10 分钟汇报（30 秒电梯陈述 + Q&A）

---

*本骨架稿与 roadmap 同步维护；任何一处数据更新，先改 roadmap（登记惯例），再同步本稿。*