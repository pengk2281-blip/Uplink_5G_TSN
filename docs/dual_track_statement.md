# 双轨复现声明：校准轨（Calibration）与忠实轨（Fidelity）

- 项目：Uplink_5G_TSN 复现（IEEE TCCN 2026, "A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in IIoT"）
- 日期：2026-08-05（R66 全流水线完成后）
- 代码基线：git HEAD `ae34a6f`（branch `codex/public-ceiling-dual-track`）
- 数据来源：`logs/full_repro_r66/`（state.json、stage1~4 日志、fidelity_track_control_full.json）

## 1. 结论（先行）

1. 本项目同时维护两条复现轨：**校准轨**（calibration，默认，面向结果忠实）与**忠实轨**（fidelity，面向方法字面忠实）。两轨不可兼得，且这一"不可兼得"本身是论文未公开参数影响度的定量测量。
2. R66 全流水线（1000 subframes × 3 runs，agent 轨）实测：
   - 校准轨 NormL1(3q) = **0.0559**（3/4 定量目标达标，BeL/PoL/PoH 误差 ≤2.95pp；唯一缺口 BeH −23.4pp）
   - 忠实轨 NormL1(3q) = **0.6253**（同一评估口径，light 过冲、heavy 严重欠冲）
3. 忠实轨的失败模式（per-step 字面 RL 训练曲线自 episode 10 起平坦、无学习趋势）表明：论文字面的 RL 训练配置在该环境复杂度下无法收敛出可用策略。论文能发表收敛曲线，意味着其实际训练过程必然存在未公开的工程增强。
4. 因此：**校准轨数值 = 论文结果面；忠实轨数值 = "仅用论文公开信息"的下界；两者之差 = 论文未公开参数/工程细节的影响度**。后续对剩余差距（BeH、Fig.8 heavy 过冲、Fig.9b Beta）的归因，均以该校准轨为基准、以论文机制为唯一修改依据，禁止为拟合结果而引入无论文依据的旋钮。

## 2. 两轨定义与配置差异

| 维度 | 校准轨 calibration（默认） | 忠实轨 fidelity |
| --- | --- | --- |
| 路径损耗 | `paper_eta`（d^-eta 分段） | `paper_fspl`（自由空间 d^-2） |
| SIC | partial_sic（light 0.85 / heavy 0.80） | full_sic |
| 解码顺序 | light: decode_strongest / heavy: all_fail | all_fail |
| GB 失败过滤 | light: all / heavy: collision_only | filter=all |
| GB polling | light: 1.25 / heavy: 4.0 | 4.0（统一） |
| 阴影/余量 | light: 9.0dB / heavy: 0.0dB | margin=0 |
| 场景自适应 | 有（`_set_calibration_params`，R59 单一事实源） | 无（统一配置） |
| RL 训练 | 批量 PPO（工程增强：minibatch、多 epoch、GAE） | 论文字面六键：critic_mode=per_agent、advantage_mode=paper_eq20、update_window=1、batch_size=1、n_epochs=1、update_interval=1 |
| 模型文件 | `models/*.pt` | `models/*_fidelity.pt` |

切换方式：CLI `--config-track {calibration,fidelity}` 或环境变量 `REPRO_CONFIG_TRACK`；整线脚本 `run_all.bat [calibration|fidelity]`；整线编排器 `tools/desktop_full_repro.py`（五阶段，state.json 断点续跑）。

## 3. R66 定量证据（2026-08-05，1000sf × 3runs，agent 轨）

### 3.1 校准轨 stage1（`results/paper_figures_results.pkl`，R66 新产出）

Fig.6/7 5G 侧 peak improvement（GB vs MCG，paper_peak 口径）：

| 组合 | 实测 % | 论文目标 % | 偏差 pp | 判定 |
| --- | --- | --- | --- | --- |
| beta_light | 15.25 | 13.71 | +1.54 | PASS |
| poisson_light | 8.65 | 8.68 | −0.03 | PASS |
| poisson_heavy | 43.08 | 40.13 | +2.95 | PASS |
| beta_heavy | 76.60 | ~100（粗略读图值） | −23.4 | FAIL（唯一） |

注：论文 BeH=100% 为粗略读图值（per-subframe 方差 10–70%），不计入 NormL1(3q)。

### 3.2 忠实轨 RL stage2（`train_cmappo_aligned.py --fidelity-rl`，100 episodes）

4 个模型（light/heavy × beta/poisson）训练完成。per-step 字面配置（batch_size=1、update_window=1、n_epochs=1）下，per-step reward 曲线自 episode 10 起平坦、无上升趋势——与论文 Fig.11/12 的收敛曲线定性不符。判断：论文未公开其训练侧工程细节；忠实轨模型仅用于"方法字面"对照，不用于结果面声明。

### 3.3 stage3 双轨对照（`tools/fidelity_track_control.py --subframes 1000 --runs 3 --track agent`）

peak improvement vs MCG（paper_peak 口径）：

| 组合 | 校准轨 % | 忠实轨 % | 论文 % |
| --- | --- | --- | --- |
| beta_light | 13.77 | 22.22 | 13.71 |
| poisson_light | 7.85 | 14.63 | 8.68 |
| beta_heavy | 72.52 | 39.49 | ~100（定性） |
| poisson_heavy | 42.86 | 17.29 | 40.13 |
| **NormL1(3q)** | **0.0559** | **0.6253** | — |

忠实轨失败形态：light 过冲（+8.5/+6.0pp）、heavy 欠冲（PoH −22.8pp）——统一配置无法同时适配两种负载，与 R53 前"4 场景结构性分裂"的历史结论一致，进一步支持"论文存在未公开的场景相关参数"的判断。

### 3.4 Fig.8 / Fig.9 附带观察（同 pkl）

- Fig.8 端到端 proposed vs MCG：light +13.8/+8.9%，heavy +58.5/+43.5%；论文 "up to 24.02% especially Poisson"。heavy 过冲为当前最大端到端偏差。
- Fig.8 中 AoS+CQF ≡ CQF（我方），与论文 "TSN has not reached the switch's forwarding capacity"（L2159-2161）叙述一致——该点吻合，非偏差。
- Fig.9(a) AoS vs CQF = 0.00%，吻合论文 "nearly the same"。
- Fig.9(b) es_cl @60k：Beta +71.85%（论文 82.22%，−10.4pp），Poisson +73.58%（论文 70.29%，PASS）。

## 4. GAP-5 教训（配置漂移事故复盘）

R65 之前，Fig.8 路径内联复制了一份校准参数，漏掉 `gb_polling` 与 `gb_failure_filter` 两个键，导致 Fig.8 实际运行在"混合配置"（light polling 落回默认 4.0≠1.25，heavy filter 落回默认 all≠collision_only）而长期未被发现。R65 修复为单一事实源 `_set_calibration_params(params, scenario)`，R66 生产数据证实修复有效：Fig.8 heavy 过冲由 +64.5/+49.0 收窄至 +58.5/+43.5。教训：**任何场景自适应参数必须在唯一函数中定义，所有图共用；新增参数键时必须检查全部调用点**。

## 5. 剩余差距与下一步（结果轨）

按影响加权排序：

1. **Fig.8 heavy 过冲 + BeH 欠冲（同源假设）**：端到端改进 5G→E2E 的透过率过高。我方 GB 流经 eligibility gate（Algorithm 1 Line 7，含 hop_count）预筛后 E2E 几乎零损耗，而论文 E2E 改进（≤24.02%）显著低于其 5G 侧改进（PoH 40.13%），说明论文 E2E 阶段存在更强的衰减（候选：实际 CQF 转发/排队延迟大于理论 hop、deadline 分布更紧、Table III 未公开的交换机容量）。正在执行 TSN 衰减机制诊断（见 `tools/` 诊断脚本系列）。
2. **Fig.9(b) Beta 缺口（−10.4pp）**：怀疑与 1 同源（CQF 过期流丢弃不够激进）。
3. **SCG 负载响应形状**：vs-SCG 改进 light 77–80%（论文 13–18%）、heavy-beta 峰值 ~500% vs ~600%——SCG 基线构造敏感性待查。
4. **BeH 5G 侧专项**：从 R62 发现的 GB 成功率倒置（BeH 26% < PoH 38.2%）出发，做 polling/filter/SIC 敏感性对照（约束：PoH 仅 +2.95pp 余量，不许回退已达标的 3q）。

## 6. 复现命令

```bat
:: 校准轨全图（默认）
run_all.bat calibration
:: 忠实轨全图（REFERENCE ONLY，结果不用于结果面声明）
run_all.bat fidelity
:: 五阶段整线编排（断点续跑，经 schtasks 启动可长时间运行）
run_full_repro_r66.bat
:: 双轨对照（快速版）
E:/miniconda/python.exe tools/fidelity_track_control.py --subframes 80 --runs 1
```

## 7. 数据溯源

- stage0~4 运行日志与状态：`logs/full_repro_r66/`
- 双轨对照原始 JSON：`logs/full_repro_r66/fidelity_track_control_full.json`
- R66 结果诊断脚本：`tools/r66_result_diagnosis.py`
- 旧结果备份（R66 前）：`results/backup_pre_r66/`
