## 论文复现偏差诊断与改进路线

### 当前偏差全景 (eta=5.5, polling=1, paper_peak, 100sf, 2runs)

| 场景 | 仿真值 | 论文值 | 偏差 | 性质 |
|------|--------|--------|------|------|
| Poisson heavy (overall) | 30.81% | 40.13% | -23.2% | 欠 |
| Beta heavy (peak) | 46.91% | 100.0% | -53.1% | 严重欠 |
| Poisson light (overall) | 13.19% | 8.68% | +52.0% | 过 |
| Beta light (peak) | 26.20% | 13.71% | +91.1% | 严重过 |

归一化 L1 = 2.19，四个场景全部偏离。但偏差方向呈现清晰的结构性分裂：heavy 场景全欠，light 场景全过。

---

### 三个颠覆性发现

**发现 1: eta 是假信号**

之前的三阶段扫描(465 组合, 8 小时)认为 eta=5.65 是全局最优。但新实验表明 eta 在 2.0~6.0 全范围内对 beta_heavy 的影响不超过 1 个百分点。无论 polling=1 还是 polling=3，eta 的变化几乎不改变任何指标。之前扫描捕捉到的"最优"本质上是噪声波动，不是真实信号。

| eta | BeH peak (poll=1) | BeH peak (poll=3) | PoH overall (poll=1) |
|-----|-------------------|-------------------|----------------------|
| 2.0 | 45.77% | 129.88% | 31.10% |
| 3.0 | 46.11% | 129.77% | 28.65% |
| 4.0 | 46.11% | 128.61% | 29.70% |
| 5.5 | 46.91% | 129.08% | 30.81% |
| 6.0 | 46.63% | 129.08% | 30.98% |

**结论**: eta 不再是需要优化的参数，可以固定为任意合理值(如 4.0，标准 urban 场景)。

**发现 2: gb_polling 是真正的主导杠杆，但命中点在非整数位置**

| polling | PoH (目标40.13%) | BeH (目标100%) | PoL (目标8.68%) | BeL (目标13.71%) |
|---------|-----------------|----------------|-----------------|-----------------|
| 1 | 30.81 (-23%) | 46.91 (-53%) | 13.19 (+52%) | 26.20 (+91%) |
| 2 | 59.80 (+49%) | 76.86 (-23%) | 12.99 (+50%) | 32.73 (+139%) |
| 3 | 74.82 (+86%) | 129.08 (+29%) | 13.53 (+56%) | 32.68 (+138%) |

线性插值的命中点：PoH 需要 polling≈1.3，BeH 需要 polling≈2.4。没有整数 polling 值能同时命中两个 heavy 目标。

**发现 3: heavy 和 light 场景存在结构性张力**

light 场景在所有 polling 值下都稳定超调约 50%~140%，且 polling 变化几乎不影响 light 场景的值。这意味着 light 场景的超调不是 polling 参数的问题，而是另一个独立的结构性偏差。

---

### 根因分层

**第一层: GB 容量机制 (解释 heavy 场景 ~50% 缺口)**

当前 GB 容量公式：`capacity = reserved_slots × min(ctu_density, gb_polling_ctus)`

- polling=1: 总容量 = 6 flows/subframe (0+1+2+3)×1
- polling=2: 总容量 = 12 flows/subframe
- polling=3: 总容量 = 18 flows/subframe

Beta heavy peak 下约有 220 个 GB-eligible 失败流，但 polling=1 只能救 6 个。论文报 100% 改善意味着 GB 救回了相当大比例的 MCG 失败流。这需要有效 polling 在 2~3 之间。

**第二层: 4 个已识别的代码级缺失 (可能贡献 ~20% 额外缺口)**

> **[2026-07-10 诊断更新]** 4 个缺口已逐项验证，详见 `docs/mechanism_gap_diagnosis_2026-07-10.md`。
> 诊断结论：3 个为误报/已修复，1 个为解释选择（测试证明原解释正确）。
> 项目已触及论文忠实复现天花板，剩余差距源于未公开参数。

| 缺失机制 | 位置 | 影响 | 诊断状态 |
|----------|------|------|----------|
| 无真 K-repetition | system_model_v3.py:102 定义了 gf_repetitions=1 但从未使用 | GF 可靠性被低估，同时改变失败流池大小 | **误报**：mcg_gf_noma_v3.py:377-412 已使用 `for rep in range(gf_repetitions)` |
| 单次 GB 重试 | mcg_gf_noma_v3.py:449 仅给一次 GB 机会 | 容量溢出时丢失可恢复流(level alarm 5ms 内有 3~4 次机会) | **误报**：mcg_gf_noma_v3.py:493-503 已实现多子帧重试，`_can_retry_next_subframe` L521-544 |
| 流生成限制在 slot 0-3 | simulation_v4.py:519 | 消除了 Case-1 延迟场景，使 deadline 人为宽松 | **解释选择**：测试启用 slots 0-7 后 NormL1 0.7136→1.8361，证明原解释正确 |
| 碰撞 CTU 全失败 | system_model_v3.py:356 不尝试最强信号解码 | 保守估计碰撞损失 | **非缺口**：Algorithm 2 while 循环仅遍历 N^sc，collision CTU 作为干扰处理（Eq.9）|

**第三层: Light 场景超调的独立根因**

Light 场景(10,000 设备)流量低、碰撞少，GB 的边际改善相对 MCG baseline 被高估。可能原因：
- 论文中 light 场景的 baseline 可能包含更多背景噪声或干扰
- light 场景的设备数/覆盖范围参数可能不同
- "overall" 指标在低流量场景的统计波动更大

---

### 改进路线 (按优先级排序)

**优先级 1 (最高 ROI): 实现分数 GB 容量**

目标: 让有效 polling 可以取 1.3 或 2.4 这样的非整数值。

方案: 在 `mcg_gf_noma_v3.py` 的 `_reserved_ctu_capacity()` 中，将 `gb_polling_ctus_per_reserved_slot` 改为浮点数，容量向下取整后以概率分配额外 1 个 CTU。例如 polling=2.4 时，每个 reserved slot 有 40% 概率提供 3 个 polled CTU、60% 概率提供 2 个。

预期效果: 找到使 BeH≈100% 的 polling 值(约 2.4)，同时 PoH 通过 flow_mix 微调逼近 40%。

**优先级 2: 多子帧 GB 重试**

目标: 允许被 GB 容量溢出排队的流在后续子帧继续尝试(直到 deadline)。

方案: 修改 `mcg_gf_noma_v3.py` 中的 retransmission buffer 逻辑，未服务的流保留在 buffer 中直到 deadline 过期。

预期效果: 对 level alarm (5ms deadline, 40 slots budget) 最有效，可增加 3~4 次 GB 机会，提升 GB 有效容量而不改变 polling 参数。这尤其有助于 heavy 场景在 peak 附近排队、在非 peak 子帧消化。

**优先级 3: 诊断 light 场景超调**

目标: 理解 light 场景为何一致超调 50%~140%。

实验:
- 检查 light 场景的 MCG-only baseline 绝对值是否与论文一致(如果 baseline 偏低，改善率自然偏高)
- 测试 light 场景在不同设备数(5000, 8000, 12000)下的行为
- 比较 light 场景的 GF 成功率与 heavy 场景

**优先级 4 (可选): 恢复 eta 为 4.0**

既然 eta 不影响结果，将默认值改回 4.0 (标准 urban macro-cell) 更合理。这样 `paper_public` profile 的 `unpublished_assumptions` 可以减少一项。

**优先级 5 (长期): 全 slot 流生成 + SIC 最强信号解码**

这两个修改涉及 simulation 核心逻辑，需要较多工作量，但各自可能贡献 5~10% 的改善。

---

### 执行计划建议

**短期 (2-3 小时):**
1. 实现分数 polling (改 `_reserved_ctu_capacity` + SystemParameters 类型)
2. 运行 polling 精扫 (1.0~3.0, 步长 0.25) × 4 scenarios
3. 找到使 BeH≈100% 的 polling 值
4. 在该 polling 下微调 flow_mix 使 PoH 逼近 40%

**中期 (半天):**
5. 实现多子帧 GB 重试
6. 重新评估 4 场景指标
7. 诊断 light 场景超调根因

**长期:**
8. 全 slot 流生成
9. K-repetition 机制
10. 最终全参数联合扫描
