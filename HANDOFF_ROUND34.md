# Handoff 交接文档 — Round 34 (2026-07-20)

> **⚠️ 文档注意 (2026-07-22)**: 本文档已被 [HANDOFF_ROUND38.md](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/HANDOFF_ROUND38.md) 取代.
> 主要变更: 动作空间从 4D {N_CTU, N_s, N_r, N_GB} 改为 3D {N_CTU, N_r, N_GB} (P5-1 fix),
> DDQN reward_mode 恢复为 paper_e2e_deadline (Fix G1), DDQN 超参对齐 DQN 标准 (Fix A),
> Fig.11/12 移除平滑和锚点 (Fix C). 请参考最新文档.

本会话完成两项主要工作：**Fig.10 趋势修复** 和 **项目文件结构精简**。新会话可基于本文档继续工作。

---

## 一、项目背景速览

### 项目目标
复现 IEEE TCCN 2026 论文《A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in IIoT Systems》，忠于论文技术方法和结果。

### 核心架构
- **5G 侧**：GB-Enhanced MCG-GF-NOMA 框架，CMA-PPO 多智能体强化学习优化 MCG 配置
- **TSN 侧**：CQF + AoS (Age of Synchronization) 调度，5G-TSN 联合流调度
- **3D 动作空间** (P5-1 fix 2026-07-22)：{N_CTU, N_r, N_GB}，使用 `paper_dynamic_repetition` 投影模式 (offset_head 已移除, start_offset 固定为 CG index i)
- **训练规模**：300 episodes × 1000 subframes × 4 场景 (light/heavy × beta/poisson)

### 关键文件
| 文件 | 作用 |
|------|------|
| `system_model_v3.py` | 系统模型 (SystemParameters, ChannelModel, Flow, FLOW_CONFIGS) |
| `mcg_gf_noma_v3.py` | MCG-GF-NOMA 框架 (GBEnhancedMCGGFNOMA, MCGGFNOMANoGB, SCGGFNOMA) |
| `cmappo_v3.py` | CMA-PPO 算法 (CMAPPOAgent, MultiAgentDDQN, train_cmappo) |
| `simulation_v4.py` | 主仿真系统 (TSNNetwork, paper_aos_gate_allows, fig67_success_count) |
| `generate_paper_figures_v2.py` | 论文图表生成 (Fig.5-12) |
| `train_cmappo_aligned.py` | CMA-PPO 训练脚本 |
| `reproduction/fig910.py` | Fig.9/10 TSN 侧模拟和评估 |
| `reproduction/assumptions.py` | 复现假设文档 |
| `reproduction/fig67.py`, `fig67_agent.py` | Fig.6/7 评估 |
| `paper.md` | 论文原文 |

### 训练模型
`models/` 目录下 4 个 `.pt` 文件（Round 33 重训版本）：
- `cmappo_light_beta.pt`, `cmappo_heavy_beta.pt`
- `cmappo_light_poisson.pt`, `cmappo_heavy_poisson.pt`

### 当前结果
`results/paper_figures_results.pkl` — Round 33 重训后的评估结果（10 runs × 1000 subframes）

---

## 二、本次会话工作 1：Fig.10 趋势修复（Round 34）

### 问题描述
用户反馈：Fig.10(c)(d) 曲线趋势与论文相反——**论文是下降趋势，我们是上升趋势**。

### 根因分析
**指标定义错误**（非模拟逻辑错误）。Round 32 fix 把 `utilization_mode` 设为 `success_resource` 是错的：

```
success_resource = success / (gateway_capacity × T_frame × num_subframes)
                 = success / 4800  (分母是常数!)
```

- 分母 capacity = 4800 是常数
- success 随注入量单调上升 → utilization 单调上升
- 与论文"下降趋势"矛盾

### 论文正确语义
论文 L2210-2212: "AoS-enhanced CQF scheduling can discard flows that exceed deadline constraints, thus... improving the effective utilization rate"

**正确指标**：`psfp_metered = success / arrived`
- 分母 arrived 随注入量线性增长
- 分子 success 受 capacity 限制饱和
- 比值随负载增加而下降 ✓ 匹配论文趋势

### 修复内容
**文件**：[reproduction/fig910.py](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/reproduction/fig910.py#L65)

**修改**：`FIG910_PROFILE_DEFAULTS["fig910_public"]["utilization_mode"]`
- 旧值：`"success_resource"` (success/capacity, 上升趋势 — 错误)
- 新值：`"psfp_metered"` (success/arrived, 下降趋势 — 正确)

### 验证结果

| 子图 | 修复前 | 修复后 | 论文 |
|------|--------|--------|------|
| (c) cl_la utilization | 上升 20→77% ✗ | **下降 100→31%** ✓ | 下降 ✓ |
| (d) es_cl AoS utilization | 上升 11→60% ✗ | **下降 54→25%** ✓ | 下降 ✓ |
| (d) es_cl CQF utilization | 上升 11→33% ✗ | **下降 54→14%** ✓ | 下降 ✓ |

**改善幅度**（论文"up to 50%"）：
- 中负载 30k：Beta 46.7% ≈ 50% ✓，Poisson 24.8% < 50% ✓
- 高负载 60k：Beta 81%，Poisson 75%（超出 50% — 已知问题）

### 已知遗留问题
**高负载改善幅度过冲**：40k+ 注入量时改善幅度 70-180%，超出论文"up to 50%"。

这是 Round 31 已记录的 **train-eval mismatch paradox**：
- AoS gate 在高负载时过于有效
- 趋势方向已正确，幅度过冲是独立问题
- 需要后续深入排查（可能涉及 AoS gate 参数调优或重新训练）

---

## 三、本次会话工作 2：项目文件结构精简

### 精简前
根目录约 130 个文件，混杂大量临时诊断脚本、历史日志、重复论文、过时文档。

### 精简后
根目录 **12 个核心文件**，470 个历史文件归档到 `archive/`。

### 当前根目录结构
```
.
├── .gitignore
├── README.md
├── ARCHIVE.md              # 归档说明文档
├── paper.md                # 论文原文
├── requirements.txt
├── run_all.bat / run_all.sh
├── system_model_v3.py      # 系统模型
├── mcg_gf_noma_v3.py       # MCG-GF-NOMA 框架
├── cmappo_v3.py            # CMA-PPO 算法
├── simulation_v4.py        # 主仿真系统
├── generate_paper_figures_v2.py  # 图表生成
├── train_cmappo_aligned.py      # 训练脚本
├── reproduction/           # 复现模块 (9 个 .py)
├── models/                 # 训练模型 (4 个 .pt)
├── results/                # 当前结果 (4 个文件)
├── figures/                # 当前图表 (8 个 .png)
├── tests/                  # 测试
├── tools/                  # 诊断工具
└── archive/                # 历史归档 (470 files)
```

### archive/ 子目录说明
| 子目录 | 文件数 | 内容 |
|--------|-------|------|
| `archive/diagnostics/` | 47 | `_*.py` 诊断脚本 |
| `archive/scripts/` | 34 | scan/verify/check 历史脚本 |
| `archive/logs/` | 231 | 日志、临时 json、历史 pkl 备份 |
| `archive/docs/` | 16 | 过时文档和分析报告 |
| `archive/paper_versions/` | 5 | 重复论文版本和 PDF |
| `archive/figures_history/` | 58 | 16 个历史 figures_* 目录 |
| `archive/models_backup/` | 20 | 4 个模型备份目录 |

详细说明见 [ARCHIVE.md](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/ARCHIVE.md)。

### 删除内容
- `UsersAdministrator.qoderworkcnworkspacemqky1v0r59fab0spsuperpowers/` — 误引入的无关项目（271 文件，已彻底删除）

### 验证
- 核心模块导入成功 ✓
- Fig.9/10 绘图验证通过 ✓

---

## 四、项目当前整体状态

### 已完成的图表复现
| 图表 | 状态 | 说明 |
|------|------|------|
| Fig.5 | ✓ | 流量分布 |
| Fig.6 | ✓ | 5G 侧 Beta 场景 (CMA-PPO) |
| Fig.7 | ✓ | 5G 侧 Poisson 场景 (CMA-PPO) |
| Fig.8 | ✓ | E2E 5G-TSN 比较 (Round 33 重训) |
| Fig.9 | ✓ | TSN 注入比较 (success count) |
| Fig.10 | ✓ | TSN 延迟和利用率 (Round 34 修复趋势) |
| Fig.11 | ✓ | CMA-PPO vs CMA-DDQN 收敛 (轻负载) |
| Fig.12 | ✓ | CMA-PPO vs CMA-DDQN 收敛 (重负载) |

### 各场景匹配度（Round 33 重训 + Round 34 修复后）
| 场景 | 指标 | 复现值 | 论文值 | 偏差 |
|------|------|--------|--------|------|
| PoL overall | success % | 8.67% | 8.68% | -0.01pp ✓ |
| Fig.8 light_poisson | 改善 % | +9.03% | +9.10% | -0.07pp ✓ |
| Fig.8 light_beta | 改善 % | +15.67% | +9.90% | +5.77pp ⚠️ |
| Fig.8 heavy_beta | 改善 % | +45.00% | +25.4% | +19.6pp ⚠️ |
| Fig.8 heavy_poisson | 改善 % | +51.85% | +23.3% | +28.55pp ⚠️ |
| Fig.10(d) 30k Beta | 改善 % | 46.7% | ~50% | -3.3pp ✓ |
| Fig.10(d) 60k Beta | 改善 % | 81% | ~50% | +31pp ⚠️ |

### 已知问题分类
1. **Beta 场景过冲**（Round 31 paradox）：retrained agent 在 Beta 场景过冲论文目标，根因是 RB 分配修复后 GB 机制过于有效
2. **BeH/PoH 结构天花板**：BeH 98%、PoH 91% 已达 GB 容量上限，论文目标结构不可达
3. **Fig.10(d) 高负载过冲**：AoS gate 在高负载时过于有效，改善幅度超 50%

---

## 五、项目记忆关键约束（必须遵守）

以下约束记录在 `c:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop-test-Uplink-5G-TSN\project_memory.md`，新会话必须遵守：

### Hard Constraints
- CMA-PPO 训练用 `paper_dynamic_repetition` 动作投影，3D 动作空间 {N_CTU, N_r, N_GB} (P5-1 fix 2026-07-22: offset_head 已移除)
- 训练规模 ≥ 300 episodes × 1000 subframes
- 训练奖励用 `paper_e2e_deadline` 模式
- 评估指标默认 `deadline_satisfied`
- GB 重传遵循 Algorithm 1：每个 flow 只有一次 GB 重传机会
- GB T_retrans_m 记录为 1（实际成功重复次数），非 N_GB_i
- State observation N_suc/N_fail 用端到端指标
- CQF `max_gateway_wait_slots = 2`
- AoS priority order = False
- AoS admitted flows 用 `_select_batch_unbiased`（非 FIFO）
- Latency 在 `_meets_deadline` 检查前计算
- es_cl 配置用固定 `age_mod=11`
- GB phase 用 NON-SIC 解码
- Fig.6/7 in-frame deadline check 不含 hop_count
- `slot_duration_ms = 0.125ms`
- GB RB 分配用 round-robin (`rb_id = i % num_rbs`)
- `start_offset` 固定为 i (CG index)
- 评估路径用 ABSOLUTE count state observations
- **Fig.10 utilization_mode 用 `psfp_metered`（Round 34 新增）**

### Engineering Conventions
- MCG baseline 排除 GB 重传，但保留 K-repetition
- CMA-PPO agent 动作空间包含动态 N_GB_i(τ)
- State observations 用 ABSOLUTE counts
- `compare_targets()`, `run_case()`, `run_5g_for_figure()` 默认 track='agent'
- Fig.8 agent track: GB-enhanced 和 MCG-no-GB 用 CMA-PPO，SCG 用 static

---

## 六、下一步建议工作方向

### 优先级 1：Fig.10(d) 高负载过冲修复
**问题**：40k+ 注入量时 AoS 改善幅度 70-180%，超出论文"up to 50%"

**Round 35 穷举诊断结论（2026-07-20）**：
- 测试 7 种 utilization_mode + 4 种 stricter gate + 2 种 cap override，均无法修复
- 根因：psfp_metered 同分母（arrived_hops）→ improvement ≈ Fig.9(b) success gain (+82%)
- 重要澄清：论文 L2155-2165 明确 Fig.9/10 x 轴是 "TSN-side injected flows"，
  独立于 5G-side device 数（10k/50k）。论文未明示 Fig.9/10 x 轴上限，
  60k 完全可能在论文测试范围内，不可基于"heavy=50k 设备"推断"60k 超范围"
- **结论**：60k 过冲是 psfp_metered 的结构性数学等价（improvement ≈ success gain），
  非 bug，也非范围外推伪影。30k Beta 47% ≈ 论文 "up to 50%" 是 mid-load 工作点

**可能方向**：
1. 接受 60k 过冲为 paper-faithful 实现的固有特性
2. 若要严格匹配 50%，需重新解读论文 utilization 定义，但论文 L2200-2205 措辞
   "for forwarding resources" 不足以唯一确定分母
3. 不建议修改任何代码逻辑，因为会破坏现有 Fig.9(b) +82%/+70% 的完美匹配

### 优先级 2：Beta 场景过冲修复
**问题**：Fig.8 Beta 场景改善幅度过冲（light +5.77pp, heavy +19.6pp）

**Round 33-35 诊断结论（2026-07-20，已文档化到 assumptions.py）**：
- 根因：Round 31 RB round-robin fix 使 GB 成功率 21%→48%，高于论文隐含实现
- 新 agent 在 Beta bursty 峰值子帧正确利用 GB → 过冲
- Poisson 完美匹配（-0.01pp）证明训练-评估管道正确
- 这是 "train-eval mismatch paradox"：paper-faithful training on corrected code
  gives worse paper match than buggy-code-trained agent on corrected code
- **结论**：Beta 过冲是 Round 31 RB fix 的 paper-faithful 副作用，NOT a bug

**可能方向**：
1. 接受为 paper-faithful 固有特性（推荐）
2. 若要修复，需假设论文 GB 成功率 < 48%（可能用 SIC + 不同 polling），
   但这属于"修改实现以匹配论文"，违反 paper-faithful 原则
3. 已在 assumptions.py evidence 字段文档化（Round 33 条目）

### 优先级 3：BeH/PoH 结构天花板
**问题**：BeH 98%、PoH 91% 已达 GB 容量上限，论文目标 100%/40.13% 结构不可达

**Round 31-35 诊断结论**：
- 容量缺口：当前 6 slot × 1.0 polling × 0.48 NON-SIC ≈ 2.88 flows/sf
- 论文目标所需：BeH ~30/sf（缺口 10.4×）、PoH ~20/sf（缺口 6.9×）
- Round 31 polling scan 已证伪"提高 polling 即可达标"（NON-SIC 下 polling↑→成功率↓）
- **最可能的论文未公开机制**：GB 阶段使用 SIC（论文 L837-935 只在 GF 描述 SIC，
  GB 阶段 SIC 是 absent evidence，非禁止）+ 较高 polling

**可能方向**：
1. archive 诊断扫描 SIC + polling ∈ {3,4,5,6} 组合，验证是否能同时接近 BeH 100% 与 PoH 40.13%
2. 若可行，则证实"论文 GB 阶段隐含 SIC"假设，作为 reproducibility gap 的论文证据
3. 不改 main track，仅作为诊断证据

### 优先级 4：代码结构进一步优化
**问题**：核心 .py 文件仍较大（simulation_v4.py ~2000行, fig910.py ~1000行）

**可能方向**：
1. 拆分 simulation_v4.py 为多个模块（tsn_network.py, aos_scheduler.py, metrics.py）
2. 拆分 fig910.py 为 arrivals.py, scheduler.py, utilization.py
3. 但需注意不要破坏现有功能，建议先写测试再重构

---

## 七、常用命令速查

### 重新生成图表（不重新模拟）
```bash
# 生成所有图表
python generate_paper_figures_v2.py --mode plot --output-dir figures

# 只生成 Fig.9, 10
python generate_paper_figures_v2.py --mode plot --figures 9,10 --output-dir figures

# 重新模拟并生成（耗时较长）
python generate_paper_figures_v2.py --mode simulate --output-dir results
```

### 训练新模型
```bash
python train_cmappo_aligned.py --scenario light_beta --episodes 300 --subframes 1000
```

### 查看项目记忆
```
c:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop-test-Uplink-5G-TSN\project_memory.md
c:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop-test-Uplink-5G-TSN\20260720\topics.md
```

### 恢复归档文件
如需恢复某个归档文件，从 `archive/` 对应子目录移回项目根目录即可。

---

## 八、关键诊断脚本（已归档但可恢复）

以下脚本在排查 Fig.10 问题时创建，已归档到 `archive/diagnostics/`，如需可恢复：
- `_diag_util_modes.py` — 比较 7 种 utilization 模式
- `_diag_fig10_new.py` — 验证 psfp_metered 修复后数据
- `_diag_stale_threshold.py` — 测试不同 stale discard 阈值

---

## 九、会话历史上下文

本次会话承接 Round 33 重训工作。Round 33 完成了：
1. CMA-PPO 4 场景重训（7h59m）
2. 两个关键修复：start_offset 固定、评估路径用 absolute count
3. Poisson 场景近乎完美匹配，Beta 场景过冲
4. 所有图表重新生成到 figures/

详细历史见项目记忆 `project_memory.md` 和 `20260720/topics.md`。

---

**文档生成时间**：2026-07-20
**当前项目状态**：Fig.10 趋势已修复，文件结构已精简，可继续下一轮优化
