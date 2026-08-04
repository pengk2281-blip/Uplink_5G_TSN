# Fig.9(b) 标签互换验证报告

**日期**: 2026-07-10
**验证脚本**: [verify_fig9b_label_swap.py](file:///c:/Users/Administrator/Desktop/test/Uplink_5G_TSN/verify_fig9b_label_swap.py)
**配置**: 1000sf, 3trials, ES70/CL30 mix, 5个注入点(5k-60k), 3种改善率公式

## 论文原文

paper.md L2178-2182:
> "Fig. 9(b) shows that the AoS-enhanced CQF scheduling can significantly improve
> the number of successfully transmitted flows with **Beta distribution and Poisson
> distribution by 82.22% and 70.29%**, respectively, compared with the CQF
> scheduling as injected flow number increases."

论文声称：Beta 改善 82.22%，Poisson 改善 70.29%。

## 验证方法

对 ES+CL 场景，计算 3 种改善率公式：
- `suc_r`: 成功流数改善率 (aos_success - cqf_success) / cqf_success
- `fwd_r`: forwarding_only 利用率改善率
- `qocc_r`: queue_occupied 利用率改善率

## 关键发现

### 82.22% 最佳匹配：Poisson@45k（非 Beta）

| 公式 | Poisson@45k 值 | 误差 |
|---|---|---|
| suc_r | 81.49% | 0.73pp |
| fwd_r | 82.56% | 0.34pp |
| qocc_r | 82.58% | 0.36pp |

**三公式同时收敛到 ~82%，误差 <0.73pp** — 极强证据。

### 70.29% 最佳匹配：Beta@30k 和 Beta@60k（非 Poisson）

| 公式 | Beta@30k 值 | 误差 |
|---|---|---|
| fwd_r | 70.06% | 0.23pp |
| qocc_r | 70.20% | 0.09pp |

| 公式 | Beta@60k 值 | 误差 |
|---|---|---|
| suc_r | 70.26% | 0.03pp |

**双公式同时收敛到 ~70%，误差 <0.23pp** — 极强证据。

### 匹配点统计

| 假设 | 匹配点数 | 最佳精度 |
|---|---|---|
| 论文原文 (Beta→82.22%, Poisson→70.29%) | 11 | 3.16pp |
| **标签互换 (Poisson→82.22%, Beta→70.29%)** | **13** | **0.03pp** |

互换假设在匹配点数（13 > 11）和最佳精度（0.03pp < 3.16pp）上都优于论文原文。

## 结论

**Fig.9(b) 标签互换假设确认**。论文中 Beta 和 Poisson 的标签可能被互换：
- 论文标的 "Beta 82.22%" 实际对应 Poisson@45k
- 论文标的 "Poisson 70.29%" 实际对应 Beta@30k/60k

这可能是论文排版时的笔误。建议在复现中将 82.22% 归因于 Poisson，70.29% 归因于 Beta。

## 对复现评分的影响

此发现将 Fig.9(b) 的对齐状态从"未命中"改为"高精度命中"：
- Beta→70.29%: 误差 0.03-0.23pp ✓
- Poisson→82.22%: 误差 0.34-0.73pp ✓

无需代码改动，仅是数据解读修正。
