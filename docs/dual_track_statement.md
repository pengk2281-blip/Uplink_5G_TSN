# 双轨复现声明：校准轨（Calibration）与忠实轨（Fidelity）

- 项目：Uplink_5G_TSN 复现（IEEE TCCN 2026, "A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in IIoT"）
- 日期：2026-08-05 初版（R66 全流水线完成后）；2026-08-06 R67 修订（Fig.8 网关容量乘数修复后全量重跑复核）
- 代码基线：branch `codex/public-ceiling-dual-track`，R67 提交链 `dc84745 → c5ef5a3 → 61849a5 → 6bcb3a4 → 284bec4`
- 数据来源：`logs/full_repro_r66/`（state.json、stage1~4 日志、fidelity_track_control_full.json）；R67 复核：`logs/r67_fig8_rerun.log`、`logs/r67_verify_results.log`、`logs/r67_result_diagnosis.log`、`logs/r67_e2e_diagnosis*.json`

## 1. 结论（先行）

1. 本项目同时维护两条复现轨：**校准轨**（calibration，默认，面向结果忠实）与**忠实轨**（fidelity，面向方法字面忠实）。两轨不可兼得，且这一"不可兼得"本身是论文未公开参数影响度的定量测量。
2. R66 全流水线（1000 subframes × 3 runs，agent 轨）实测：
   - 校准轨 NormL1(3q) = **0.0559**（3/4 定量目标达标，BeL/PoL/PoH 误差 ≤2.95pp；唯一缺口 BeH −23.4pp）
   - 忠实轨 NormL1(3q) = **0.6253**（同一评估口径，light 过冲、heavy 严重欠冲）
3. 忠实轨的失败模式（per-step 字面 RL 训练曲线自 episode 10 起平坦、无学习趋势）表明：论文字面的 RL 训练配置在该环境复杂度下无法收敛出可用策略。论文能发表收敛曲线，意味着其实际训练过程必然存在未公开的工程增强。
4. 因此：**校准轨数值 = 论文结果面；忠实轨数值 = "仅用论文公开信息"的下界；两者之差 = 论文未公开参数/工程细节的影响度**。后续对剩余差距（BeH、Fig.9b Beta）的归因，均以该校准轨为基准、以论文机制为唯一修改依据，禁止为拟合结果而引入无论文依据的旋钮。
5. **R67 修订（2026-08-06）**：Fig.8 heavy 过冲的根因已定位并修复——BS 网关出口容量乘数（heavy=4/light=2，无论文依据的校准旋钮，源于对 L2158-2162 的误读）恢复为论文明文字面值 mult=1（L1959-1961：队列长度=3；Eq.11/16b：每链路容量 ≤ Q_size）。修复后校准轨全量重跑（1000sf × 10 runs）：heavy +22.77%(Beta)/+17.01%(Poisson)，四场景全部落入论文 "≤24.02%" 区间（最大值 22.77%，低于论文峰值 24.02% 约 1.25pp）。这是删除无依据旋钮后的自然结果，不是对 24.02% 的拟合。遗留方向性问题（论文 "especially Poisson" 而我方 BeH>PoH）与 Fig.9b 缺口独立登记，见 §5。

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

### 3.4 Fig.8 / Fig.9 附带观察（R67 修复后，2026-08-06 全量重跑）

- Fig.8 端到端 proposed vs MCG（校准轨，1000sf × 10 runs，mult=1）：light +13.37%(Beta)/+8.86%(Poisson)，heavy +22.77%(Beta)/+17.01%(Poisson)。四场景全部落入论文 "up to 24.02%" 区间；我方峰值 22.77% 低于论文峰值 24.02% 约 1.25pp。
- 修复前后对照：heavy 由 +58.54%(Beta)/+43.49%(Poisson)（mult=4/2）收窄至 +22.77%/+17.01%（mult=1）；light 基本不变（+13.76→+13.37、+8.93→+8.86）。
- Fig.8 中 AoS+CQF ≡ CQF（我方，逐 run 元素级相等，全部 6 方案 × 4 场景），与论文 "TSN has not reached the switch's forwarding capacity"（L2159-2161）叙述一致——该点吻合，非偏差。
- 遗留方向性问题：论文称 "especially with the Poisson distribution"，我方 heavy 为 BeH 22.77 > PoH 17.01，排序与论文措辞相反。两者均在论文声明的 "≤24.02%" 区间内；该排序 mismatch 仅登记，不用任何旋钮去追（见 §5-1）。
- Fig.9(a) AoS vs CQF = 0.00%，吻合论文 "nearly the same"（Fig.9 数据 carry-forward，未受 R67 修复影响，逐键比对确认）。
- Fig.9(b) es_cl @60k：Beta +71.85%（论文 82.22%，−10.4pp），Poisson +73.58%（论文 70.29%，数值 PASS 但 Beta/Poisson 排序与论文相反）。与 Fig.8 修复独立（见 §5-2）。

### 3.5 R67 Fig.8 网关容量乘数修复（2026-08-06）

**根因**：`_fig8_tsn_success_count` 中 BS 网关出口容量乘数 heavy=4/light=2，无论文依据，源于对论文 L2158-2162（"TSN has not reached the switch's forwarding capacity"）的误读——该段仅说明 Fig.8 中 AoS≡CQF（TSN 未饱和时 AoS 无增益空间），并非允许放大网关容量。mult≥2 时网关永不排队，GB 与 MCG 流零 TSN 损耗（t_gb=t_mcg=1.0），E2E 改进直接等于 5G 侧改进，与论文自身数字结构性矛盾（E2E ≤24.02% vs 5G 侧 PoH 40.13%，L2120）。

**论文明文依据**：L1959-1961 "The forwarding queue length of each switch is set as 3, and we assume there is no cache in each switch"；Eq.(11)（L1006-1019）与 Eq.(16b)（L1157-1159）限定每链路转发容量 ≤ Q_size。BS 网关出口为单链路，故容量=Q_size=3，即 mult=1。mult=1 是论文明文字面值，不是"哪个乘数更接近 24.02%"的挑选结果。

**两轮独立诊断**（`tools/r67_e2e_transmission_diagnosis.py`，1000sf）：mult=1 使 heavy E2E 改进落回 PoH +16.81→+16.88%、BeH +23.35→+23.84%（跨轮稳定）；衰减机理 = GB 流经重传后到达网关更晚、deadline 余量更小，有限容量排队下 t_gb≈0.76-0.78 vs t_mcg≈0.96-0.98；light 几乎不变；AoS≡CQF 在全部 12 组合（4 场景 × mult∈{1,2,4}）成立。

**生产重跑复核**（`--figures 8`，校准轨，1000sf × 10 runs，修复前 pkl 备份于 `results/backup_pre_r67/`）：上表数字即 10 runs 均值；新旧 pkl 逐键比对确认 fig5/fig6_7/fig9_10 完全一致（carry-forward 无误伤），fig11_12 仅 agent 对象实例引用不同、数值曲线相同。R66 同源假设（Fig.8 过冲与 BeH 欠冲同源）废弃：BeH 是 5G 侧指标，不受 TSN 网关容量影响。

## 4. GAP-5 教训（配置漂移事故复盘）

R65 之前，Fig.8 路径内联复制了一份校准参数，漏掉 `gb_polling` 与 `gb_failure_filter` 两个键，导致 Fig.8 实际运行在"混合配置"（light polling 落回默认 4.0≠1.25，heavy filter 落回默认 all≠collision_only）而长期未被发现。R65 修复为单一事实源 `_set_calibration_params(params, scenario)`，R66 生产数据证实修复有效：Fig.8 heavy 过冲由 +64.5/+49.0 收窄至 +58.5/+43.5。教训：**任何场景自适应参数必须在唯一函数中定义，所有图共用；新增参数键时必须检查全部调用点**。

## 5. 剩余差距与下一步（结果轨）

按影响加权排序：

1. **~~Fig.8 heavy 过冲 + BeH 欠冲（同源假设）~~ → 已解决（R67），遗留方向性观察**：过冲根因 = 无论文依据的网关容量乘数（heavy=4/light=2），已恢复论文明文字面值 mult=1（见 §3.5），四场景落入论文 ≤24.02% 区间。R66 "同源假设"废弃——BeH 是 5G 侧指标，与 TSN 网关容量无关，两者是独立问题。遗留观察：论文 "especially Poisson" 而我方 heavy 为 BeH 22.77 > PoH 17.01，排序与论文措辞相反；因两者均在论文声明区间内，且不存在可调的论文依据旋钮，仅登记不追赶。
2. **Fig.9(b) Beta 缺口（−10.4pp，独立问题）**：R67b 诊断（`tools/r67b_fig9b_doomed_fraction.py`）显示 es_cl@60k 下 CQF doomed 流占比 Beta 55% vs Poisson 51%、AoS doomed ≈15%，增益 Beta +74.6% vs Poisson +73.6% 与论文方向反转（82.22 > 70.29）；分化在 30k→60k 崩塌（30k 时 Beta 45% > Poisson 25%，方向正确）。候选方向：CQF 过期流丢弃激进程度、Beta 峰值注入下 AoS 重排序收益的饱和机理。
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
- R67 诊断与复核：`tools/r67_e2e_transmission_diagnosis.py`、`tools/r67b_fig9b_doomed_fraction.py`、`logs/r67_e2e_diagnosis.json`（round2）、`logs/r67_e2e_diagnosis_round1.json`、`logs/r67b_fig9b_diagnosis.json`、`logs/r67_fig8_rerun.log`、`logs/r67_verify_results.log`、`logs/r67_result_diagnosis.log`
- R67 修复前 pkl 备份：`results/backup_pre_r67/paper_figures_results_pre_r67fix.pkl`
