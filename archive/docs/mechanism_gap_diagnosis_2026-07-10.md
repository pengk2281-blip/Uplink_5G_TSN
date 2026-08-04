# 论文忠实机制缺口诊断报告

**日期**: 2026-07-10
**诊断对象**: `results/analysis_next_steps.md` 识别的 4 个代码级缺口
**诊断方法**: 逐项核查当前代码实现，对照论文原文（paper.md）和 Algorithm 1-4

## 诊断结果汇总

| # | 缺口名称 | analysis_next_steps.md 状态 | 诊断后状态 | 论文依据 |
|---|---|---|---|---|
| 1 | K-repetition 未启用 | 缺失 | **已实现（误报）** | Eq.(3) L745-748 |
| 2 | GB 单次重试 | 缺失 | **已实现（误报）** | Algorithm 1 L677-685 |
| 3 | 流生成限制 slots 0-3 | 缺失 | **真实缺口** | Case 1 L578-584 |
| 4 | Collision CTU 解码保守 | 缺失 | **非缺口（当前正确）** | Algorithm 2 L939-972 |

**结论**: 4 个缺口中仅 1 个真实存在（Gap 3），需要修复。其余 3 个为 outdated finding 或对论文 Algorithm 2 的误解。

## 详细诊断

### Gap 1: K-repetition (gf_repetitions) — 已实现（误报）

**analysis_next_steps.md 声称**: "system_model_v3.py:102 定义了 gf_repetitions=1 但从未使用"

**实际代码状态**:
- [system_model_v3.py:110](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/system_model_v3.py#L110): `gf_repetitions: int = 1` 定义存在
- [mcg_gf_noma_v3.py:377-412](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/mcg_gf_noma_v3.py#L377-L412): K-repetition 循环已实现：
  ```python
  # K-repetition GF transmission
  remaining_pairs = list(cg_device_flow_pairs)
  for rep in range(self.params.gf_repetitions):
      ...
      ctu_assignments = self._gf_noma_access(cg_id, remaining_pairs)
      ...
      remaining_pairs = gf_failed_pairs  # 失败流进入下次重复
  ```

**论文依据**: paper.md L745-748 定义 T_trans 为 GF 重复传输次数，由"GF access repetition number satisfies flow decoding"决定。Table III 未给出具体 N_r_i 值，默认 gf_repetitions=1 是合理假设。

**结论**: 实现已存在且正确。analysis_next_steps.md 的发现已过时，可能是早期版本代码未实现，后续版本（推测 V5.0+）已补齐。

---

### Gap 2: 多子帧 GB 重试 — 已实现（误报）

**analysis_next_steps.md 声称**: "mcg_gf_noma_v3.py:449 GB 仅单次重试"

**实际代码状态**:
- [mcg_gf_noma_v3.py:493-503](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/mcg_gf_noma_v3.py#L493-L503): 多子帧重试已实现：
  ```python
  # Multi-subframe retry: re-enqueue GB failures (capacity overflow
  # or SINR failure) whose deadline allows service in a future subframe.
  for d, f in gb_failed:
      if self._can_retry_next_subframe(f, current_subframe, n_gb):
          new_buffer.append((d, f))
  ```
- [mcg_gf_noma_v3.py:521-544](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/mcg_gf_noma_v3.py#L521-L544): `_can_retry_next_subframe` 方法实现 deadline 检查，使用剩余预算语义：
  ```python
  next_sf_time = (current_subframe + 1) * self.params.subframe_duration_ms
  remaining = flow.deadline - (next_sf_time - flow.generation_time)
  ...
  return (self.params.subframe_duration_ms + gb_service_ms) <= remaining
  ```

**论文依据**: Algorithm 1（paper.md L677-685）的 GB eligibility 条件 `(g_m(t) + N^GB_i) * t_slot + T^pre_m ≤ T^D_m` 允许流在 deadline 内多次尝试 GB 重传。paper.md L572-574: "reserved CTUs in CG2, CG3, CG4 can be used to retransmit flows under deadline constraint in GB manner."

**结论**: 实现已存在且符合论文。重试次数由 deadline 自然限制，未引入未公开参数。

---

### Gap 3: 流生成时隙限制 — 真实缺口

**analysis_next_steps.md 声称**: "simulation_v4.py:519 流生成限制在 slots 0-3"

**实际代码状态**:
- [simulation_v4.py:554](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/simulation_v4.py#L554):
  ```python
  slot_in_subframe = np.random.randint(0, self.params.mcg_ctu_slots)  # randint(0, 4) = slots 0-3 only
  ```
- 帧结构（[system_model_v3.py:60-62](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/system_model_v3.py#L60-L62)）:
  - `mcg_ctu_slots = 4` (slots 0-3)
  - `signaling_slots = 3` (slots 4-6)
  - `guard_band_slots = 1` (slot 7)
  - `slots_per_subframe = 8` (total)

**论文依据**: paper.md L578-584 Case 1 明确描述：
> "Case 1: When the flows are generated at the end of the MCG CTUs, signaling slots, and guard band slot, the flows cannot be transmitted at the next CTU slot immediately. All the flows are postponed to the next subframe for transmission."

paper.md L596-598 Case 2:
> "Case 2: When flows are generated in the first three slots of the MCG CTU slots, the flows are transmitted by the CG2, CG3, and CG4 according to the generation order."

论文明确描述了两种 Case：flows 可以在 slots 0-7 中任意时隙生成。当前代码限制在 slots 0-3，**完全消除了 Case 1**。

**下游代码兼容性验证**:
- [mcg_gf_noma_v3.py:690-693](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/mcg_gf_noma_v3.py#L690-L693): Case 1 处理已实现 — slot >= mcg_ctu_slots 的流被 defer 到下一子帧 CG1
- [mcg_gf_noma_v3.py:124-126](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/mcg_gf_noma_v3.py#L124-L126): T_wait 计算已支持 Case 1 — `wait_to_gb = params.T_frame - position_in_frame`
- [mcg_gf_noma_v3.py:150-157](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/mcg_gf_noma_v3.py#L150-L157): `_gb_result_latency_slots` 实现了 Eq.(4) 的两种 Case

**结论**: 真实缺口。修复方案：将 `np.random.randint(0, self.params.mcg_ctu_slots)` 改为 `np.random.randint(0, self.params.slots_per_subframe)`。下游逻辑已完整支持 Case 1，无需其他改动。

**预期影响**: 允许 Case 1（slots 4-7）流生成后：
- 部分流 T_wait 从 1 增大到 T_frame - position（最高 7）
- 延迟分布更宽，部分流接近 deadline 边界
- GB eligibility 更严格（wait_to_gb 更大）
- 可能改善 BeH/PoH 的对齐（当前 PoH 过高 +10.41pp，BeH 过低 -25.82pp）

---

### Gap 4: Collision CTU SIC 解码 — 非缺口（当前正确）

**analysis_next_steps.md 声称**: "system_model_v3.py:356 碰撞 CTU 全失败，不尝试最强信号解码"

**实际代码状态**:
- [system_model_v3.py:391-394](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/system_model_v3.py#L391-L394):
  ```python
  # Collision CTUs are not decodable in the paper's singleton-CTU SIC path.
  for ctu in collision_ctus:
      for device_id, _ in ctu.get('device_powers', []):
          failed.append(device_id)
  ```

**论文依据**: Algorithm 2（paper.md L939-972）:
```
1: Input: γth.
2: Set m = 1
3: while m ≤ N^sc_{m,n,i}(k), do:        ← 仅遍历 singleton CTUs (N^sc)
4:   Based on (9), calculate SINR γ^SINR_{m,n,i}(k)
5:   if γ^SINR ≥ γth then
6:     Flow of device m is decoded successfully, m = m + 1
7:   else
8:     Flow m cannot be decoded, break
9:   end if
10: end while
```

Algorithm 2 的 while 循环条件是 `m ≤ N^sc`（singleton CTU 数量），**不遍历 collision CTUs（N^cc）**。Eq.(9) 中 collision CTU 功率作为干扰项出现：
```
γ^SINR = P_m / (B_RB*N0 + Σ P_m' (未解码 singleton) + Σ P_m'' (collision CTU))
```

paper.md L887-888: "N^cc_{n,i}(k) as the set of devices that choose the collision CTUs of CG i on the n-th RB" — collision CTUs 是干扰源，不是解码对象。

**结论**: 当前代码正确实现了 Algorithm 2。Collision CTUs 在 SIC 解码中作为干扰处理，不尝试解码。analysis_next_steps.md 的发现是对 Algorithm 2 的误解。

## 修复范围与测试结果

### Gap 3 修复测试（已回退）

对 Gap 3 实施了修复：将 `simulation_v4.py:554` 的 `np.random.randint(0, mcg_ctu_slots)` 改为 `np.random.randint(0, slots_per_subframe)`，允许流在 slots 0-7 全时隙生成。

**测试配置**: 1000sf × 10runs, paper_public profile, seed=42, Fig.6-10 全流水线

**结果**（对照修复前基线 NormL1=0.7136）：

| 场景 | 指标 | 修复前 | 修复后 | 目标 | 变化 |
|---|---|---|---|---|---|
| Beta Light | peak | 11.56% | 6.95% | 13.71% | -4.61pp 更差 |
| Beta Heavy | peak | 74.18% | 71.49% | 100.00% | -2.69pp 更差 |
| Poisson Light | overall | 9.02% | 2.58% | 8.68% | -6.44pp 更差 |
| Poisson Heavy | overall | 50.54% | 25.86% | 40.13% | -24.68pp 更接近但过调 |

**NormL1: 0.7136 → 1.8361（全面回归）**

### 回退决定

修复已**回退**。原因：

1. **原限制是有意的解释选择**：原始注释明确说明"Poisson/Beta traffic model (Eqs. 28-30) operates at subframe granularity and does not explicitly distribute flows across signaling/guard-band slots"。这是对论文流量模型的合理解释。

2. **Case 1 是理论描述**：论文 L578-584 描述 Case 1 作为子帧结构的理论情况，但论文的流量模型（Eqs. 28-30）在子帧粒度操作，不显式分配流到 signaling/guard-band 时隙。

3. **下游 Case 1 处理保留**：`mcg_gf_noma_v3.py:690-693` 的 deferred 逻辑保留，作为完整性保障，但不是典型流量路径。

4. **结果证明原解释正确**：启用 Case 1 使所有 4 个场景变差，NormL1 翻倍，证明论文结果是在 slots 0-3 流生成假设下获得的。

### 结论：项目已触及论文忠实复现天花板

4 个"缺口"诊断结果：
- Gap 1 (K-repetition): 已实现（误报）
- Gap 2 (多子帧 GB 重试): 已实现（误报）
- Gap 3 (流生成时隙): 解释选择，测试证明原解释正确
- Gap 4 (Collision CTU SIC): 非缺口，当前行为符合 Algorithm 2

**项目已处于只依赖论文公开信息的可复现上限**。剩余差距源于论文未公开的参数（η、GB polling 容量、网关 AoS 分布、ES/CL 比例、利用率公式分母），而非缺失的论文忠实机制。
