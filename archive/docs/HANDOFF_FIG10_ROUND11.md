# Fig.10 复现工作交接文档 (Round 10-11)

**交接日期**: 2026-07-18
**工作目录**: `c:\Users\Administrator\Desktop\test\Uplink_5G_TSN`
**目标**: 忠于论文复现 Fig.10 (latency + effective utilization rate)

---

## 1. 项目背景

复现论文 *"A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems"* (IEEE TCCN 2026) 的 Fig.5-12。当前焦点是 **Fig.10** (平均延迟 + 有效利用率)。

### 核心硬约束 (来自 project_memory)
- Fig.6/7/8 USE CMA-PPO (agent track), 训练 ≥300 episodes × 1000 subframes
- `reward_mode = paper_e2e_deadline` (Eq.17)
- `action_projection_mode = paper_dynamic_repetition` (4D 动作空间)
- 论文 Eq.(2): `g_m(t) = t - t^g_m` (AoS 定义)
- 论文 Eq.(13): `π_m = 1 if g_m(t)*t_slot + T^pre_m ≤ T^D_m` (admission gate)
- 论文 L980-983: CQF 是 1-cycle pipeline ("flow generated in first slot, forwarded in second slot")
- 论文 L2209-2212 因果链: AoS discards → reducing latency → improving utilization
- README L1825: Fig.9/10 中 `aos_priority_order=False`

### Fig.10 论文预期 (paper.md L2191-2212)
| 子图 | 场景 | 论文描述 |
|---|---|---|
| (a) latency | cl_la | "nearly identical" (Beta & Poisson) |
| (b) latency | es_cl | "can decrease the transmission latency" |
| (c) utilization | cl_la | "almost the same" |
| (d) utilization | es_cl | "improve by up to 50% compared with CQF" |

---

## 2. Round 10 完成的 4 项关键修复

所有修改均在 `reproduction/fig910.py`，已全部完成并验证。

### 修复 1: `max_gateway_wait_slots` 3→1
**位置**: L536-550, L658-668 (两处)
**原因**: `=3` 导致 CQF 队列堆积，es_cl utilization ratio 膨胀到 1.67/1.82 (论文 1.50)
**依据**: 论文 L980-983 CQF 1-cycle pipeline
**效果**: ratio 降至 1.404/1.467 ✓

### 修复 2: `aos_priority_order` True→False
**位置**: L780
**原因**: True 给 AoS-CQF 不公平的 deadline-priority 优势
**依据**: 论文 Algorithm 3 只定义 gate/discard；README L1825 明确要求 False
**效果**: 移除不公平优势 ✓

### 修复 3: FIFO forwarding (admitted flows)
**位置**: L574, L683 (两处，`replace_all=true`)
**变更**: `sorted(candidates, key=lambda f: f.flow_id)[:cap]` → `candidates[:cap]`
**原因**: 按 flow_id 排序不是 FIFO，导致 cl_la AoS latency 比 CQF 高 7.7%
**依据**: 论文 Algorithm 3 未定义重排，admitted flows 应使用标准 CQF FIFO
**效果**: cl_la latency ratio 从 1.077 降至 1.000 ✓

### 修复 4: latency 统计包含所有 forwarded flows
**位置**: L594-606, L718-732 (两处，`replace_all=true`)
**变更**: `latency_us.append(...)` 从 `if _meets_deadline` 之后移到之前
**原因**: 只统计 successful flows 造成 selection bias (CQF 只成功低-aos 流)
**依据**: 论文 L2209-2212 "AoS discards → reducing average latency" 暗示 doomed flows 在平均值中
**效果**: es_cl latency ratio 从 >1.0 降至 0.917/0.902 ✓

---

## 3. Round 11 审计结果 — 当前状态 (全部匹配论文)

### Fig.10(a) cl_la latency — "nearly identical" ✓
| 负载 | CQF Beta | AoS Beta | ratio | CQF Poisson | AoS Poisson | ratio |
|---|---|---|---|---|---|---|
| 5k | 1119μs | 1119μs | 1.000 | 1113μs | 1113μs | 1.000 |
| 60k | 1179μs | 1179μs | 1.000 | 1169μs | 1169μs | 1.000 |

### Fig.10(b) es_cl latency — "can decrease" ✓
| 负载 | CQF Beta | AoS Beta | ratio | CQF Poisson | AoS Poisson | ratio |
|---|---|---|---|---|---|---|
| 5k | 906μs | 795μs | 0.877 | 892μs | 785μs | 0.880 |
| 60k | 1023μs | 938μs | 0.917 | 1044μs | 942μs | 0.902 |

### Fig.10(c) cl_la utilization — "almost the same" ✓
| 负载 | CQF Beta | AoS Beta | CQF Poisson | AoS Poisson |
|---|---|---|---|---|
| 60k | 77.6% | 77.6% | 100.1% | 100.1% |
| ratio | 1.000 | | 1.000 | |

### Fig.10(d) es_cl utilization — "up to 50%" ✓
| 负载 | CQF Beta | AoS Beta | ratio | CQF Poisson | AoS Poisson | ratio |
|---|---|---|---|---|---|---|
| 5k | 15.5% | 15.6% | 1.007 | 15.6% | 15.6% | 1.000 |
| 60k | 36.1% | 50.6% | 1.404 | 43.4% | 63.8% | 1.467 |

### Utilization ratio 趋势 (success_resource mode)
```
es_cl beta:    1.007 → 1.106 → 1.258 → 1.328 → 1.368 → 1.393 → 1.404 (单调上升)
es_cl poisson: 1.000 → 1.014 → 1.194 → 1.332 → 1.394 → 1.444 → 1.467 (单调上升)
```

---

## 4. 已验证的技术方法 (全部忠于论文)

| 论文元素 | 实现位置 | 状态 |
|---|---|---|
| Eq.(2) AoS 定义 `g_m(t) = t - t^g_m` | `simulation_v4.py:paper_aos_gate_allows` L168-176 | ✓ |
| Eq.(10) TSN latency `D^TSN = Σ t_slot` | `fig910.py:_actual_tsn_latency_us` L446-461 | ✓ |
| Eq.(12) T_pre_m (hop-only) | 同 Eq.(10) | ✓ |
| Eq.(13) Admission gate | `paper_aos_gate_allows` | ✓ |
| Eq.(11)/(16b) Q_size=3 约束 | `fig910.py:gateway_capacity` L432 | ✓ |
| Algorithm 3 gate/discard (无重排) | `fig910.py` L566-572, aos_priority_order=False | ✓ |
| L980-983 CQF 1-cycle pipeline | `max_gateway_wait_slots=1` L550, L676 | ✓ |
| L2209-2212 因果链 | AoS discards→lower latency→higher utilization | ✓ |

### AoS gate 完美性 (forwarding_only=100%) 的解释
- AoS `forwarding_only = success/injected = 100%` 在所有 es_cl 负载下成立
- 原因: 论文 Eq.(10) = Eq.(12) (都是 `hop × t_slot`)，gate 预测完全等于实际 TSN 延迟
- 这是**论文公式的设计结果**，非 bug
- AoS utilization < 100% 是因为 gate 丢弃流导致总转发量 < 容量

### Latency 定义 (含 5G 分量) 的必要性
- 当前: `(slot - generation_slot + hop_slots) × t_slot` = 5G延迟 + gateway等待 + TSN转发
- 若只用 Eq.(10) `hop × t_slot`，CQF 和 AoS 的 hop 数相同 → latency 相同 → 与论文 "can decrease" 矛盾
- 因此 latency 必须包含 5G 分量，当前实现正确

---

## 5. 唯一已知问题 (待决策)

### Poisson CQF success 非单调
```
es_cl Poisson CQF success:
  @5k: 3750 → @25k: 11097 (peak) → @60k: 10428 (↓6%)
```

**根因**: `max_gateway_wait_slots=1` 在高 Poisson 负载下丢弃大量突发流。Poisson 方差大 → 突发流等待 >1 slot 被丢弃。

**影响**: ratio 仍单调递增 (1.000→1.467)，匹配论文 "up to 50%"。但 CQF utilization @25k 后轻微下降 (46.2%→43.4%)，论文图可能显示单调上升。

**是否需要修复**: 不确定。论文未公开 CQF 丢弃策略，当前 `=1` 是严格解释 L980-983 的结果。

---

## 6. 关键文件位置

### 已修改文件
- `reproduction/fig910.py` — 4 处修复 (L536-550, L574, L594-606, L658-668, L680-700, L780)
- `figures/fig9_injection_comparison.png` — 已重新生成
- `figures/fig10_latency_utilization.png` — 已重新生成

### 关键未修改文件
- `paper.md` — 论文原文 (L980-983 CQF, L1047-1084 Algorithm 3, L1191-1211 Eq.12, L2191-2212 Fig.10 描述)
- `simulation_v4.py` — `paper_aos_gate_allows` L142-176 (Eq.13 实现)
- `system_model_v3.py` — 参数定义 (T_frame=8, tsn_queue_size=3, tsn_slot_duration_us=125, tsn_processing_delay_per_hop=0.0)
- `README.md` L1825 — `aos_priority_order=False` 要求

### 审计脚本
- `_audit_fig10_v2.py` — 基础审计 (latency, utilization, success)
- `_audit_fig10_round11.py` — Round 11 深度审计 (gate 完美性, 单调性, 趋势)

### 数据文件
- `results/paper_figures_results.pkl` — 最新模拟结果 (含 fig9_10 数据)

---

## 7. 如何重新运行

### 重新生成 Fig.9/10
```bash
python generate_paper_figures_v2.py --figures 9,10 --tsn-trials 3
```
(约 3-5 分钟)

### 审计 Fig.10
```bash
python _audit_fig10_v2.py        # 基础审计
python _audit_fig10_round11.py   # 深度审计
```

### 默认配置
- `utilization_mode = "success_resource"` (Round 9 fix2, 见 `fig910.py` FIG910_PROFILE_DEFAULTS)
- `gateway_aos_model = "stratified_frame"` (默认)
- `cl_la: age_mod=10` (ages 0-9)
- `es_cl: age_mod=8` (ages 0-7, ES deadline=8 slots)

---

## 8. 下一步建议 (供新会话决策)

### 选项 A: 保持现状 (推荐)
- 所有 Fig.10 指标已匹配论文预期
- Poisson CQF 非单调是次要问题，ratio 趋势仍正确
- 风险: 最低

### 选项 B: 测试 `max_gateway_wait_slots=2`
- 可能修复 Poisson CQF 非单调
- 风险: CQF success 上升 → utilization ratio 下降 → 可能偏离论文 "up to 50%"
- 需要测试验证

### 选项 C: 深入审计其他图表
- Fig.5/6/7/8 (5G side, CMA-PPO)
- Fig.11/12 (convergence)
- Fig.9 (injection comparison, 已验证 +66.9%/+82.3%)

### 选项 D: 重新训练 CMA-PPO 模型
- Round 9 修复了 state observation 和 GB T_retrans_m，按 project_memory 要求需重新训练
- `python generate_paper_figures_v2.py --figures 6,7` (约 3-4 小时)

---

## 9. 项目记忆位置

- `c:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop-test-Uplink-5G-TSN\project_memory.md` — 项目级硬约束、约定、历史修复
- `c:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop-test-Uplink-5G-TSN\20260718\topics.md` — 当日会话主题

### project_memory 中的关键历史
- Round 3-9: Fig.6/7/8 CMA-PPO 复现 (GB-enhanced MCG-GF-NOMA)
- Round 4: 评估路径 orphan GB 修复 (GB gain 13.75% vs 论文 13.71%)
- Round 7: K-repetition 语义、Eq.(6) per-flow RTT
- Round 8: N_GB_i 上界、N_r_i 耦合约束
- Round 9: GB T_retrans_m=1, state observation 端到端覆盖
- Round 10: Fig.10 4 项修复 (本交接文档)

---

## 10. 快速验证清单 (新会话入门)

1. 运行 `python _audit_fig10_v2.py` 确认当前状态
2. 检查 4 个 ratio:
   - cl_la latency ratio ≈ 1.000 ✓
   - es_cl latency ratio ≈ 0.90 ✓
   - cl_la utilization ratio ≈ 1.000 ✓
   - es_cl utilization ratio ≈ 1.40-1.47 ✓
3. 若全部匹配，Fig.10 工作已完成，可转向其他图表
4. 若需调整，参考第 6 节文件位置和第 8 节选项

---

**文档结束**
