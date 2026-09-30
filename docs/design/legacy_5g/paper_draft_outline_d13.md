<!--
⚠️ 当前指引（2026-09-10）：本 d13 大纲为 D6/D7-B 旧叙事过程稿，**已被
   `paper_manuscript_draft.md` v4.0（六贡献故事序）取代，勿再作为贡献/图表依据**；
   以下 STATUS 为当时演进记录，仅留档。
STATUS v3（2026-09-04，分支裁决后）：§1 贡献声明 C1-C4 与全部数字按 legacy 口径
（R155-R168），已被守恒审计 R170-R175 推翻（负载漂移 + slot-0 相位伪影）。主目标
切换为模板 B（机理/边界研究），v3 声明与门禁判词见 docs/TCCN_positive_contribution_
standard.md v0.8 §14（C1' 对齐坍缩机理、C2' 对齐域 SRp 修复边界、C3' 学习层
ablative、C4' 守恒审计方法学）。本文件 §1 贡献声明与 §4 图表清单待按 v3 重写。
同日追记（R182 系机制主线，正文 v3.7 + 标准 v0.16）：C2' 已从"SRp 类错峰"升级为
确定性到达均衡机制族——ABP（balance4，index-mod 总量均衡）/balance_class（每类
均衡）/balance_dual（DBP，双均衡支配成员，F1∧F2 任意编号可达，R182/R182c/R182e）；
执行覆盖率闭环 R183：DBP 半部署（c*=0.5）即超全量 SRp，族性质下 ABP 同地板。
标题级 claim 现为 "Deterministic Arrival-Balanced Repair"；§1 贡献声明应以标准
v0.16 §14.2 C1'-C5' 与正文 §I-E 为准。
同日九度追记（R184，2026-09-04）：正文 §III-F 理论块升级为可引用命题
P1-P5（index-mod 总量恒等 / 类内排名每类恒等 / DBP 双均衡可达 O(P·K+N) /
类处理阶无关 / 成员变更 O(P) 重排），R184 结构门（5120 格：任意 K∈{2..32}×5
周期族×4 人口形态×4 编号×N≤40000，worst DBP 1/1、churn 6000 ops、desc 360 格
全过）为"任意 K/任意编号"声明提供计数证据，e2e 锚定 K=4 不变；G0 323 tokens
0 diffs。§1 贡献声明与 §III-F 写作以此为准。
同日十度追记（R185，2026-09-04）：P5/§VII-D 的"成员变更只需 census 重索引、
无需 O(N) 相位表重写"升级为已实现 + 逐位验证的维护设计——DBP 每设备相位 =
O(1) 按需函数（类, 类内排名 + 每类残差元组），成员变更只更新 O(P·K) census
索引（extensions/legacy_5g/tools/perturb_load_phase_control.py dbp_index_from_counts/dbp_slot_of）；
R185 门禁 20 streams×300 ops=6000 ops + 1 scale 200 ops（wall 36.3s，V1-V4
全过：逐位一致/F1∧F2/索引 ≤P·(1+K)/无 O(N) 重写，obs max 24@k8、scale 单 op
≤7 相位、比 0.00023）；正文 §III-F P5/F2 与 §VII-D 已精确化（无新数字 token，
G0 323 不变）；assumptions R185 登记；主链 32 主步（--list 33）、时长表 24 行。
-->

# D13 论文初稿框架（自包含执行文档）

> 状态：v0.1（2026-09-03，主线 D7-B 收尾起点）。适用对象：本仓库后续任何会话/新接手者，
> 可脱离对话上下文直接执行本文档。本文档只做**框架、素材索引与写作顺序**；正文写作按 §7 时间线推进。
> 前置结论（已在 roadmap/骨架/assumptions 定稿）：主线 = 周期感知调度（周期错峰 stagger +
> 周期特征 CMA-PPO，D7-B）；遮挡鲁棒性 chase（R164/R165）与资格扩展（R166）两路径负结果收口，
> 作为论文 Robustness/Discussion + Future Work，不进入正贡献。

## 1. 选题定型与贡献声明（v2，吸收 E5 系负结果）

- **建议标题 A（主线叙事）**：*Traffic-Structure-Aware Grant-Free Scheduling for Uplink
  5G-TSN under Mixed Periodic and Event-Driven Traffic*
- **建议标题 B（加验证叙事）**：A 标题 + *with a Systematic Robustness Study under
  Industrial Blockage*
- 建议正文按标题 A 写，标题 B 留给组会/拓展；不改复现对象。

**贡献声明（三正一负）**
1. **问题发现与归因（C1）**：首次系统量化"周期流+事件流混合"对 5G-TSN 上行免授权调度的失配
   （heavy @φ=0.75 掉 45–58%，agent 与 static 同步下跌），归因到观测层（缺周期结构特征）与
   机制层（配置不感知周期）；跨规模扰动无信号（R153）用于鲁棒性叙事。
2. **机制创新（C2）**：周期预留式 MCG/CTU 配置——stagger 错峰分布，静态可解释机制恢复
   80.7%（heavy_beta）/49.9%（heavy_poisson）损失（R157/D5，机制上界）。
3. **算法创新（C3）**：周期特征入观测的 CMA-PPO（21 维观测 + 混合流重训 + 预注册判定），
   D6 恢复 +65.2%/+41.7%（vs control +12.4%/+1.9%）；D7-B stagger 前提 + 特征 agent
   再叠 +104.7%/+62.5%，双场景反超 D5 静态 SRp 上界（R158-R161）；**φ 感知自适应选择
   （R167）**把 C2+C3 闭环为最终方案：φ<0.5 机制+生产 agent、φ≥0.5 D7-B，两场景达 oracle
   上界（+5.5%/+12.1%），修复单一 D7-B 的 φ=0 退化（β −15.8%/P −27%）；e2e 门
   （R168，P0-2）：φ=0.75 下 e2e 绝对增量 +26.9%/+26.0% 显著为正、增量保留率
   38.7%/32.1%（=生产 heavy 轨的 ~2 倍），φ 规则与 φ=0.5 公平重训在 e2e 口径下成立。
4. **负结果贡献（C4，入 Discussion/Future Work）**：遮挡（12 dB 掉 71–72%，R154）下两条
   候选修复——跨阶段 chase 合并分集（E5/R164/R165）与 GB 资格扩展（R166）——均以预注册
   判词 FAIL 收口；给出结构根因（collision_only 资格门使 chase 无干净入口；SINR 失败弱流
   放行挤占容量），为后续 3GPP 级阻塞/LLR 软合并工作留口。

## 2. Intro 逐段规划（每段 → 素材索引）

| 段 | 内容 | 素材来源 |
|---|---|---|
| P1 背景 | 5G-TSN/IIoT 确定性上行、免授权 GF-NOMA 动机 | 原论文 L30-90 转述 + 项目 §1.1 |
| P2 空白 | 现有工作未联合 5G 上行与 TSN；事件流假设掩盖周期错配 | roadmap §7.1 + 骨架 §2 缺口 1-3 |
| P3 问题 | 三扰动地图：规模无信号(R153)/遮挡悬崖(R154)/混合流失配(R155-156) | artifacts/legacy_5g/logs/perturb_D_cross_*.log、perturb_B_blockage.json、perturb_C*.json |
| P4 想法 | 流量结构感知：机制(stagger)+策略(特征 CMA-PPO)；遮挡修复探索 | D5-D7 结果（§4 本文件） |
| P5 贡献 | C1-C4 四句 | 见 §1 |

## 3. Method 章节骨架

- **§II System Model**：沿用复现口径（论文 5 模块）；给出"参数公开性 vs 复现假设"对照
  （assumptions.py profile；R71 η=4、R68e collision_only、R53 噪声 -132 dBm 等登记号），
  作为可复现性卖点。
- **§III Problem & Approach（主线）**：流量模型（Beta/Poisson + φ 混合扩展）→ 失配量化 →
  stagger 机制（flow-generator 层错峰，R157 口径）→ 特征扩展（20→21 维，特征=本 CG 预期
  周期到达量）→ 重训协议（300ep×1000sf，seed 42，R136 确定性纪律）。
- **§IV Robustness Study（负结果）**：遮挡注入协议（R154 探针）→ 两候选修复与预注册判词 →
  结构根因（资格门/容量稀释）→ Future Work（条件式资格、LLR 软合并、3GPP TR 38.901）。
- **§V Evaluation**：见 §4 图表清单；判词口径全部预注册（roadmap §4.0 纪律）。
- **§VI Discussion**：PoH +7.16pp 过冲（R108/R111 锚点口径）、φ regime 边界（E4/R162）、
  AoS 空转（R149/R151：0/31k 淘汰、朴素队列感知仅 +0.02%）、R142 网关价值准入。

## 4. Experiment 图表清单（编号 → 数据源 → 状态）

| 编号 | 内容 | 数据源 | 状态 |
|---|---|---|---|
| Fig.1 | 扰动失配地图（遮挡 dB / φ / 规模 → 成功流退化） | B/C/D logs | 素材齐，待成图 |
| Fig.2 | 遮挡悬崖曲线（成功率 vs 遮挡 dB，含 GB 40→11%） | perturb_B_blockage.json | 素材齐 |
| Fig.3 | 混合流 φ 扫描失配（agent vs static 同步跌） | perturb_C_mixed.json / C_agent_mixed.json | 素材齐 |
| Fig.4 | 机制上界：stagger×策略 恢复率矩阵 | perturb_D5_period_reservation.json | 素材齐 |
| Fig.5 | D6 策略恢复 vs control（300ep 曲线） | perturb_D6_*.json + retrain logs | 素材齐，需选曲线 |
| Fig.6 | D7-B 叠加：基线/SRp/D7-B/control 柱状对比 | perturb_D7_mech_policy_combo.json | 素材齐 |
| Fig.7 | φ 全矩阵 regime 边界（E4/R162 热图） | perturb_E4_phi_matrix.json | 素材齐 |
| Fig.8 | verify 锚点一致性表（3 PASS + PoH WARN） | E6_verify_anchors.json + reproduction/entrypoints/verify_results.py | 素材齐 |
| Fig.9 | （Discussion）遮挡修复探索：chase α 无解 + 资格闸门 FAIL | E5_chase_alpha_sweep.json / E5_qual_gating.json | 素材齐，可选 |
| Fig.10 | φ 感知自适应选择：ctrl/ctrl_stg/d7b/oracle/阈值规则（3-run 误差带） | d13_adaptive_oracle.json | 素材齐（R167） |
| Fig.11 | e2e 双口径对照：5G vs TSN 端到端成功流（d7b/ctrl/ctrl_stg × φ），含增量保留率与 stale 淘汰构成 | d13_e2e_agent_gate.json | 素材齐（R168） |
| Tab.I | 复现参数/假设对照表 | assumptions.py 登记册 | 素材齐 |
| Tab.II | 三扰动量化表（规模/遮挡/混合） | R153-R156 JSON | 素材齐 |
| Tab.III | 恢复与消融汇总（D5/D6/D7/E4/φ50/e2e 门） | R157-R163/R168 JSON | 素材齐 |

> φ50 公平重训（R161 完成）用于评审抗性：证明同 φ 公平下 D7-B 结论成立（artifacts/legacy_5g/logs/perturb_E4_fair_retrain_phi50.json）。
>
> 成图状态更新（D13b/c）：Fig.1-9/11 全部由 extensions/legacy_5g/tools/paper_d13_figures.py 一键生成
> （PNG 不入库，可再生）；Fig.10 = fig_adaptive_gate.png（archive/legacy_5g/tools/d13_adaptive_oracle.py）。

## 5. 负结果处理（写作口径，防审稿硬伤）

- 不隐藏：E5/R165/R166 均为**预注册判词**，直接报告"未达标 + 结构根因"，这是方法学加分项；
- 主文 §IV 篇幅 ≤1 页，详细数据入附录/补充材料；图表可选 Fig.9 单图合并两条负结果；
- 未来工作三选一留口：条件式资格（仅 GF 单副本接近 γ_th 者入 GB）、LLR 域软合并、阻塞信道建模
  （3GPP TR 38.901 O2I）；不承诺"chase 可行"，只承诺"资格门/容量稀释是根因"（已被数据支持）。

## 6. 风险与口径清单（写作时必须引用登记号，勿凭记忆）

- PoH 47.29 vs 40.13（+7.16pp）：唯一硬差距，R108/R111 锚点口径（overall vs peak），
  归因于 GB 容量配置（R30 注记），Discussion 显式声明；
- φ regime 边界：D7-B ≥ SRp 仅在崩塌区（β φ≥0.25 / P φ≥0.5）；φ=0 纯事件区生产 agent 更优
  （E4/R162）——正文主图取 φ∈{0.5,0.75,1.0} 三列，φ=0/0.25 数据进 robustness；
- TSN 段压缩（R168）：主线 e2e 增量保留率 38.7%/32.1% 高于生产 heavy 轨（r142 16-18%）
  但未达论文隐含 60%；淘汰构成几乎全为 stale（cap≈0、AoS gate=0）→ 瓶颈为网关容量/发送
  时序，正文 Evaluation 用 5G 与 e2e 双口径并列，Discussion 显式声明并指向 TSN 网关联合
  调度（roadmap §6.1）；
- E5 探针口径：static 轨 300sf×1run（R154 同源）；α 网格/资格网格见各 JSON 头部 protocol 字段；
- verify 锚点必须用 static 轨 + 固定 ANCHOR_ORDER（R163 陷阱记录），论文数字引用 R148 pkl。

## 7. 写作顺序与时间线（两周预算，主线优先）

1. **D13a（完成）**：Fig.2a/2b/3/7/adaptive-gate 成图脚本 + P0-1 闭合解（R167）+ P0-2
   e2e 门（R168，artifacts/legacy_5g/logs/d13_e2e_agent_gate.json）；Fig.1 与正文 §I/§II 初稿待补；
2. **D13b（明日下午-后天）**：Fig.4-7 + Fig.11（e2e 双口径）成图 + §III/§IV 初稿
   （Method + 主线 Evaluation）；
3. **D13c（完成，2026-09-03）**：manuscript §IV（Robustness 负结果完整正文）+
   §V（Evaluation 协议/主结果/漏杆报告纪律/regime/预注册）+ Tab.I-III 三表落盘
   （数字全部对过 logs JSON）；Fig.8/9/11 引用就位；
4. **D13d（完成，2026-09-03）**：§VI Discussion 四小节展开（TSN 漏斗压缩与口径
   澄清/AoS 空转/PoH 归因/regime 诚实与负结果方法论）+ §VII Conclusion + Abstract
   压缩定稿（~215 词）；全稿数字对表：27/27 断言 PASS + R167 数值核验（脚本可重跑）；
5. **D13e（并行/组会若有）**：组会汇报材料 = 本文档 §1 贡献 + Fig.1/6/7 + Tab.II/III，
   一套数据两处复用。

**成图入口建议**：优先复用 tools/ 既有产出（p99/p70 系列绘图脚本 + logs JSON），新建
`extensions/legacy_5g/tools/paper_d13_figures.py` 统一读 JSON 成 Fig.1-9，避免手工抄数。
