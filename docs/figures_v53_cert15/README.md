# v5.3 CERT15 评审图表包

本目录只由**已冻结的 CERT15 证据**生成，不运行训练、不重跑 CERT15。生成脚本：`tools/generate_v53_cert15_review_figures.py`。

数据源：

- `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/summary_v53_cert.json`
- `v53_panel1_main_ablations_cert.json`
- `v53_panel3_nonbler_tscai_cert.json`

## 文件

| 文件 | 内容 | 评审用途 |
|---|---|---|
| `fig1_main_arm_outcomes.png` | 主臂 `Asym_v5_r5` 的标称 SLA、AET、W-UE、3-Stress、Raw、OLLA、BLER20、TSCAI +6ms | 一眼看到 `16/18` 与两个边界失败 |
| `fig2_pareto_aet_stress3.png` | 19 臂的 AET–3-Stress 散点与 Pareto 前沿 | 说明 `Asym` 不是 Pareto 支配解；`V46_VQ` 略高，`RD` 3-Stress 更好 |
| `fig3_vq_ablation_ci.png` | 同 PID `VQ` 消融的 5 个轴，95% CI 与 Holm 状态 | 说明 VQ 显著改善 3-Stress/Raw/OLLA，不显著改善 AET/W-UE |
| `fig4_failure_boundaries.png` | 19 臂 BLER20 与 6 臂 TSCAI +4.15/+6ms | 说明 BLER20 全 19 臂都低于 85%，TSCAI +6ms 只差 1/160 |
| `fig5_cf_override.png` | 11 臂 CF batch override 与 95% CI | 说明 `Asym 57.07%` vs `NoVQ 11.09%`；高 override 是待解释边界 |
| `table1_main_arms.csv` / `.md` | 19 臂主表：Nominal/AET/W-UE/3-Stress/Raw/OLLA/BLER20/TSCAI/CF | 供外审快速核对，不必手抄报告 |

## 关键结论

- `ALL_4_COHERENT_GATES_PASS=False`；`Gate_V53_SingleArm_Core=False (4/5)`，`Gate_V53_TSCAI_MultiRegime=False (4/5)`。
- 主臂 `Asym_v5_r5`：Nominal `100.00%`、AET `72.72%`、W-UE `64.16%`、3-Stress `90.89%`、Raw `99.22%`、OLLA `94.53%`。
- 两个边界失败：BLER20 `82.34% < 85%`；TSCAI +6ms `89.38% < 90%`（`143/160`）。
- 同 PID VQ：3-Stress `+6.41 pp`、Raw `+31.15 pp`、OLLA `+42.50 pp` 显著；AET `+1.91 pp`、W-UE `+1.32 pp` 的 Holm `p=0.097`，不显著。
- `Asym` 不是 Pareto 支配解：`V46_VQ` 在 AET `72.75%`/3-Stress `91.20%` 上略高；`RD` 3-Stress `92.92%`；`r3` AET `77.12%`。

## 使用边界

- 这些图是**评审图**，不是论文最终排版图；正式投稿前需按目标期刊重绘、统一字体和尺寸。
- 不可把 `docs/figures_cn/` 的 `v4.6` 旧图与这些 CERT15 图混用；旧目录已加归档说明。
- 所有数值来自 `summary` 与 panel 的冻结字段；若重生成，脚本不会改变数据，只改变渲染。

## 重新生成

```bash
pip install matplotlib
python tools/generate_v53_cert15_review_figures.py
```

只读审计：

```bash
python tools/audit_v53_cert15.py
```
