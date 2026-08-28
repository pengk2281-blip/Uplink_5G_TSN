# 双轨复现声明：校准轨（Calibration）与忠实轨（Fidelity）

- 项目：Uplink_5G_TSN 复现（IEEE TCCN 2026, "A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in IIoT"）
- 日期：2026-08-05 初版（R66 全流水线完成后）；2026-08-06 R67 修订（Fig.8 网关容量乘数修复后全量重跑复核）；2026-08-06 R67c 修订（Fig.9b cap_first 顺序决策 + SCG 基线根因定位；SCG V1 解码对等采纳进生产）；2026-08-15 R68 修订（B4 修复：校准轨 GB 侧 partial_sic→full_sic；Fig.10 利用率口径 psfp_metered→queue_occupied；GF 碰撞语义由"解释"升级为"机制论证"；统一字面探针落地）；2026-08-26 R101 修订（P101 全撤旋钮：校准轨 light 侧 K1/K2/K3 场景旋钮撤销、两轨物理配置归一、差异仅剩 RL 训练方法；附 Fig.8 场景段 RNG 流隔离修复）；2026-08-27 R102-R113 修订（图段级 RNG 隔离；观测顺序论文化 + checkpoint 精确迁移 + 三处评估路径同步；BeH/PoH 锚口径裁决）；2026-08-28 R114-R123 修订（训练/评估观测语义统一；fig67 轨道协议纠正；run_all 全管线协议同步；工具/文档口径同步；R44 遗留同步；archive 全审；核心模拟器与工具逐行审计；数字化探针与支持模块逐行审计收尾）；2026-08-29 R124 修订（R114 修复后 calibration 轨模型重训 + Fig.8/11/12 重跑闭环：量化重训影响 Fig.8 关键指标 ≤1.02pp(GB_eff)/≤3.91pp(vsSCG)、Fig.11/12 收敛值 ≤1.2%，方向不变，生产 pkl 未覆盖）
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
6. **R67c 修订（2026-08-06）**：两项独立工作。(a) **Fig.9b cap_first 顺序决策**：方向反转的引入点被定位为 P2.3（2026-07-20，先 stale 丢弃后 cap 截断）；恢复 Round 18 顺序（cap 截断先行）后，全管线变体（1000sf × 2 trials × 12 注入点）在全部注入点恢复 Beta>Poisson，Beta@60k=81.61% 距论文 82.22% 仅 −0.61pp，cl_la AoS≡CQF 逐位保持 0.00。论文明文依据为 L1960-1961 "no cache in each switch"（队列满丢新到达者）。变体阶段的已知代价（Fig.10(d) 利用率过冲 79.6/74.9%）未在生产重跑（1000sf × 10 trials，已核验）复现——es_cl@60k 实测 24.54%(Beta)/34.40%(Poisson)，回到论文 "up to 50%" 区间内；Poisson@60k 生产值 +5.03pp 残留，登记不追赶。(b) **SCG 基线根因**：Stage 1 损失分解推翻"时延主导"假设——解码差距（SCG repetition=1 vs MCG K-repetition）为主导损失（beta_light 267 vs 145 流）；论文 L2143-2147 把 SCG 劣势只归因于时延，强烈暗示 repetition=1 是早期无论文依据的简化。V1 解码对等变体（不动生产代码，单独重算 vs-SCG）全量完成：light 比值 0.58-0.59→0.80-0.82（确证解码差距主导），primary vs-SCG beta_light 75.17%→23.71%（论文 18.29%）、poisson_heavy 197.36%→91.65%（论文 88.06%）——必要但非充分；light 达论文 0.96 的候选第二因子"到达铺展"已被 2026-07-10 全局测试否决（NormL1 0.7136→1.8361），SCG 单边铺展无论文依据。**用户决策（2026-08-06）：采纳 V1 进生产**——生产 SCG 现获 K(slot s)=4−s 的 K-repetition（CTU 固定、只重抽信道），时延记账刻意不动（论文只归因时延）；对照测试 FINAL VERDICT PASS（GB/MCG 主目标逐位不变、等价性 0 mismatch）；fig6_7+fig8 生产重跑完成并核验：vs-MCG 主目标保持（3q PASS），vs-SCG 全面收敛（beta_light peak_scg 77.49→30.55、poisson_light 80.76→31.62、poisson_heavy 197.36→115.15、beta_heavy 500.27→314.42）。见 §3.6 与 §5。
7. **R68 修订（2026-08-14/15）**：三项工作。(a) **B4 修复**：校准轨 GB 侧 partial_sic（0.85/0.80，无论文依据且造成 GB 成功率密度倒置，见 `logs/b4_beh_diagnosis.json`）替换为论文 Algorithm 2 字面 full_sic；4 个生产智能体重训 + 全量重跑（1000sf × 10runs）：BeH 76.73→**92.17**（−23.3→−7.8pp，首次脱离深 FAIL），但 BeL 14.36→8.70、PoH 43.48→54.80（回归归因于重训智能体而非物理层）、Fig.8 heavy_beta +30.11% 突破 24.02% 上限——机制忠实度与结果忠实度的显式权衡，登记为 R68。(b) **Fig.10 口径**：psfp_metered 与 Fig.9(b) 数学上不可兼得（同分母），切回 queue_occupied 以匹配论文绝对量级（CQF ~44% vs AoS ~85%@60k），登记为 R68b。(c) **GF 碰撞语义机制论证**：统一字面探针（500sf×2runs）证明若按 Algorithm 2 字面对 GF 碰撞做 SIC 瀑布解码，四场景全部崩塌到个位数（GB 无流可救，论文核心贡献消失）——论文自身结果面否定字面瀑布读法，"碰撞即干扰"（all_fail）由解释升级为机制论证，登记为 R68c；同一探针的 all_fail 变体证明统一字面配置（eta=2 + all_fail + full_sic + all + polling=4.0，零场景旋钮）静态轨即达 BeH 97.36——BeH 无需任何场景自适应调参。
8. **R71 修订（2026-08-22）：Table III 参数表回收**——paper.md 文本提取中丢失的 Table III（用户提供忠实转写 `Table_III_参数表.md/.json`，仓库根目录）包含 21 项参数。(a) **η=4 正式公开**：直接读作 d^-η 恰确证生产物理 `path_loss_exponent=4.0`（此前仅为 R43/R44 推断读法，殊途同归），"eta" 从未公开假设清单销号，`paper_fspl`（d^-2）正式排除，R68d 忠实轨路损漂移修复方向被回溯性证实；原计划的 η 双读法敏感性备案（P4）作废。(b) **RL 超参已采纳（2026-08-22 用户决策，2026-08-23 全流水线核验 PASS）**：论文公开 lr=0.001 / ξ=0.9 / clip ε=0.1 采纳为 PPOConfig 默认（提交 a864640）；两轨 8 智能体重训 + Fig.8/11/12 重跑全部完成——校准轨 Fig.8 四场景 13.26/10.74/19.67/19.39% 全在 ≤24.02% 区间（**R68 登记的 heavy_beta +30.11% 违规被修复**），Fig.11/12 PPO 4/4 上升且胜出；忠实轨 Fig.8 9.90/7.44/22.41/17.81% 同判据全过、与采纳前差 ≤2.4pp；两轨 carry-forward 零污染（P93/P93b）。另：P92 A/B 探针（P2b 协议，30ep×300sf、seed=42、light/beta、两臂同 R68d return-baseline 读法、唯一变量 lr/γ/ε）：公开值臂可学习且无失稳（C1/C2 PASS，final10 1398 vs 1407 在噪声内，B 起点更高 1383.7 vs 1359.2，best 1483>1463），采纳候选成立；但切换默认值需重训 8 个智能体 + 重跑 Fig.8/11/12，采纳决策留给用户。(c) **结构与 deadline 参数全部确认一致**：ES/CL/LA = 1/2/5 ms、T_sub=1000、8 时隙/子帧、Q_size=3、M/P/N0/RB/CTU/SINR/距离区间，复现无需改动；遗留低优先级约定核对项：start offset 论文 {1,2,3,4}（1 基）vs 复现 CG 索引（0 基）。登记 `assumptions.py::R71_TABLE_III_PARAMS_RECOVERED`。
9. **R101 修订（2026-08-26）：P101 全撤旋钮，两轨物理归一**——(a) **P100 消融**（arm A=三旋钮栈 / B=K2+K3 / C=K1+K3 / D=零旋钮，官方窗口口径）证明三旋钮（K1 decode_strongest+9dB / K2 filter=all / K3 polling=1.25，均 R59 时代 fc=3.5GHz 阻尼产物、无论文依据）是耦合系统：部分移除更差（B/C 臂恶化），但 **D 臂零旋钮与 A 臂打平**——旋钮在 fc=2.5GHz（R76）新工作点下已失效。(b) **P101 预注册评估**（判据 G1-G5 提交 87e8008 后再跑）：Stage A 两 light 校准智能体在字面物理下重训（上升收敛 beta +5.0% / poisson +4.4%）；Stage B/C 全管线重跑（1000sf × 10 runs，seed 42）。裁定：G1（Fig.6/7 light：BeL 13.09 落 [11.2,16.2] 且与忠实轨登记值**精确相同**——静态两轨 light 现已重合；PoL 6.87 落带）/G2（Fig.8 light gb_eff 10.58/8.76 vs 论文 10.33/6.34）/G3（light PPO 上升收敛）/G4a（heavy 与 R78 登记值逐位一致）/G4c/G5 全 PASS；G4b heavy_beta 字面 miss 0.04pp 经 **P101b-B0 法证关闭**（复现 R78 运行环境后四个登记 gb_eff 全部逐位复现，delta=0.0pp）——根因是 `run_fig8_schemes` 缺 R67c 级场景段 RNG 隔离，gb_enhanced 抽流使场景段耦合，重训 light 智能体改变了进入 heavy 段的流，属测量伪影而非物理/智能体回归。(c) **RNG 隔离修复采纳**（镜像 R67c：末方案后恢复 `rng_state_before_schemes`）+ **P101c 正向证明**（固定 harness 下 heavy 各方案均值在旧/新 light 状态间 EXACT 相等，零回归由构造证明）。修复后 Fig.8 典范值：light 10.20/9.18、heavy 13.97/10.14（G2 带保持；取代 R78 未修复 harness 登记值）。(d) **战略效果：校准轨不忠实面归零**——两轨配置差异只剩 RL 训练方法（校准=批量增强 PPO，忠实=字面六键），R68c 处方"统一字面物理 + 能学习的 CMA-PPO"完全落地；静态 Fig.6/7 light 两轨同值，跨轨残差首次完全隔离为 RL 方法效应。用户门通过（2026-08-26），登记 `assumptions.py::R100_P100_CALIBRATION_KNOB_ABLATION` / `R101_P101_FULL_KNOB_REMOVAL_ADOPTED`。

## 2. 两轨定义与配置差异

| 维度 | 校准轨 calibration（默认） | 忠实轨 fidelity |
| --- | --- | --- |
| 路径损耗 | `paper_eta`（d^-4） | `paper_eta`（d^-4；R68d 起——此前声明的 `paper_fspl` 因设备构造期烘焙从未生效；R71：Table III 公开 η=4，d^-4 为论文公开值） |
| 载波频率（λ 常数） | 2.5 GHz（NR n41，R76 采纳；载频未公开，+2.94dB 使绝对量级与论文 Fig.6 双端闭合，Table III 全字面保持） | 同左（共享常数） |
| SIC | full_sic（2026-08-14 R68 起，两场景统一；此前 partial_sic 0.85/0.80） | full_sic |
| GF 碰撞语义 | all_fail（margin=0.0dB，两场景统一） | 同左 |
| GB 失败过滤 | collision_only（两场景统一） | collision_only（R68e 采纳，依据 L2151-2154 机制原文） |
| GB polling | 4.0（两场景统一） | 4.0（统一） |
| 阴影/余量 | margin=0（两场景统一） | margin=0 |
| 场景自适应 | 无——R101（2026-08-26）起 `_set_calibration_params` 不再按场景分支，两场景统一设上述字面值；函数保留为 Fig.6/7/8 共用的单一事实源（GAP-5 教训）。原 light 侧 K1（decode_strongest+9dB）/K2（filter=all）/K3（polling=1.25）三旋钮经 P100 消融 + P101 预注册评估（G1-G5）全部撤销 | 无（统一配置） |
| RL 训练 | 批量 PPO（工程增强：minibatch、多 epoch、GAE） | 论文字面六键：critic_mode=per_agent、advantage_mode=**paper_eq20_return_baseline**（R68d，2026-08-15 起；字面 paper_eq20 概率读法经 P2a/P2b 证明结构性无学习信号，仅留作对照）、update_window=1、batch_size=1、n_epochs=1、update_interval=1，另 adaptive_lr=False（D5 衰减在 per-step 模式每步触发） |
| 模型文件 | `models/*.pt` | `models/*_fidelity.pt` |

**R101 起两轨物理配置完全归一**：上表物理各行（路径损耗/载频/SIC/GF 碰撞/失败过滤/polling/余量）两轨同值，唯一配置差异 = RL 训练方法行。两轨数值差从此即"批量增强 PPO vs 字面六键 PPO"的纯 RL 方法效应（静态 Fig.6/7 light 已两轨同值 BeL 13.09；agent 轨 Fig.8/11/12 的跨轨差为该方法效应在端到端与训练动力学上的体现）。

**R103 公平对等比较（2026-08-27，tools/r102_fair_compare.py + logs/r102_fair_compare.json，R102 流隔离下、1000sf × 10runs、seed 42）**：在同一脚本中用独立的逐段 seed 协议对两轨各做一次新跑，消除旧 pkl 写入时间不同造成的流位置伪影。结论：
- **静态层两轨逐位一致**——Fig.6/7 static track 在 Beta/Poisson × light/heavy 四组合的 `flow_counts/mcg_no_gb/gb_enhanced/scg` = 16 个数组全部逐位相等，8 项度量（peak/overall × 4 组合）差值全为 0.00pp。物理统一已被正向证明。
- **Agent 层跨轨差**（仅剩的差异 = 纯 RL 方法效应）：
  - Fig.8 端到端 gb_eff（校准 vs 忠实，校准 agent 领先 pp）：light_beta 10.20 vs 8.16 = **+2.04**；light_poisson 9.18 vs 7.94 = **+1.24**；heavy_beta 13.97 vs 12.29 = **+1.68**；heavy_poisson 10.14 vs 10.33 = **−0.19**。轻载双场景平均领先 **+1.64pp**，重载双场景平均 **+0.75pp**——重载处字面六键 agent 因动作保守（在已饱和的基线 AoS 上能少犯错）反而使差距缩窄。
  - Fig.11/12 训练 plateau 差（R102 校准 vs R68e-faithful 重训）：light_beta 6092 vs 6471 = **−380**（校准 light 模型在 P101A 按字面物理重训时产生过一次反向漂移，属一次性流布局差异，非训练配方效应）；light_poisson 6906 vs 6475 = **+430**；heavy_beta 18874 vs 18324 = **+550**；heavy_poisson 24936 vs 23932 = **+1004**。去掉 light_beta 的一次性项后，heavy 双场景平均配方效应 ≈ **+780/episode**（heavy_beta +2.9%、heavy_poisson +4.2%）。
  - 动力学定性：两轨均过 P101-G3 样式上升收敛（P101 校准 G3/G4c PASS；忠实 R68d 修复后 4/4 上升、PPO 终值全超 DDQN）——**差距是 plateau 高低而非能否收敛**。R68d 把字面六键从"per-episode 10 起平坦（完全不会学）"救回后，残差就是"学习信号强度/样本效率"的差异：批量 PPO 的 mini-batch + 多 epoch 把梯度方差压低、每个 episode 多榨取一些更新信号，对应的 plateau 就更高一些。
- **数量级的历史变迁**：R66/R68e 时双轨 NormL1(3q) 比值 0.0559/0.6253 ≈ **11×**（物理+RL 叠加）；R101+R102 后静态层消除到 0×，仅剩 agent 层 Fig.8 平均 1.19pp 与 heavy 训练 +3-4% 的方法效应——约 90%+ 的历史数值鸿沟在 P101 撤物理旋钮一步中消除，与 R68c/R101 的"统一字面物理处方"预测一致。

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

4 个模型（light/heavy × beta/poisson）训练完成。per-step 字面配置（batch_size=1、update_window=1、n_epochs=1）下，per-step reward 曲线自 episode 10 起平坦、无上升趋势——与论文 Fig.11/12 的收敛曲线定性不符。

**R68d 更新（2026-08-15）**：平坦根因已定位并修复——Eq.20 字面概率读法 A = π̃(a|s) − V(s) 中 π̃∈(0,1) 而 V 拟合回报（量级 ~2-6），A≈−V 恒负且与动作无关（P2a 插桩 adv_pi_corr≈0.04）；叠加 D5 条件性 lr 衰减在 per-step 单样本模式下每步触发、~100 步塌缩到 lr_min。P2b A/B 验证（同种子、同六键、唯一变量为读法）：literal 1340.5→1334.4（−0.46% 平坦）vs return-baseline 1340.5→1511.0（+6.60% 上升）。生产接线已切换为 advantage_mode=paper_eq20_return_baseline + adaptive_lr=False（见 assumptions.py R68D_EQ20_RETURN_BASELINE）。忠实轨 _fidelity 模型需按新读法重训后方可用于对照声明。

**R68d 重训+重跑完成（2026-08-17）**：4 个 _fidelity 模型按新读法重训（300ep×1000sf，seed=42），全部上升（后10−前10ep：light_beta +282.5 / heavy_beta +967.3 / light_poisson +178.7 / heavy_poisson +387.3）。忠实轨 Fig.8（agent 轨，新模型，10 runs）：proposed vs MCG（AoS）light_beta +16.98% / light_poisson +14.75% / heavy_beta +21.41% / heavy_poisson +17.10%，SCG 四场景全部最低，max +21.41% vs 论文 "up to 24.02%"（重过冲的旧校准 agent 轨 heavy 侧 +45~+52%，per-step 字面 agent 显著更保守）。Fig.11/12（新读法收敛曲线，PPO+DDQN 各 4 训练）：4/4 场景 PPO 曲线上升且终值全部高于 DDQN（5279>4000 / 5799>4630 / 14182>7525 / 19687>10913），符合论文收敛性定性结论。Fig.6/7 保持 P1 静态轨结果（fig67_track=static）。

**P5 全面排查（2026-08-17，R68e）**：(1) 口径忠实性修正——论文 Fig.6（Beta）引 "at the flow peak"、Fig.7（Poisson）引 "for all the subframes"（overall），此前对 Poisson 也用 peak 窗口属口径误读；论文同时给出 vs-SCG 目标（18.29/12.97/88.06/约6×）。(2) 忠实轨 fig9/10 PNG 陈旧（8-7 旧口径）已按 queue_occupied 重绘，数据本身有效（含 R67c）；Fig.9 数值对照极佳：9a 全程 0%（论文 AoS≈CQF），9b @60k Beta 82.35% vs 论文 82.22%（差 0.13pp）、Poisson 75.05% vs 70.29%。(3) 登记册 R68c "agent 关闭 light 侧过冲" 预判被证伪——R68d 真学习 agent 下 BeL 22.95/PoL 14.97（目标 13.71/8.68），NormL1(3q) 0.5276≈静态 0.464，过冲在机制层非 RL 层。(4) 机制分解：light 侧失败以 SINR 为主（BeL 61%），'all' 过滤器把 SINR 失败也喂给 GB；且我方 light 碰撞数 Beta>Poisson，与论文 "碰撞 Poisson 更常见" 前提相悖。(5) gb_failure_filter A/B（3runs 初值）：collision_only 使 Poisson 两场景 PASS（PoL err 78%→13.5%、PoH 22%→7.8%），NormL1(3q) −40%，Beta 不变；10 runs 复核中，采纳决策待复核结果。

**R68e 采纳（2026-08-17）**：10-runs 复核成立——collision_only vs all：BeL 20.17（err 47.1%）vs 25.60（86.8%）、PoL 7.54（13.1% PASS）vs 14.95（72.3%）、BeH 89.93（10.1%）vs 87.64、PoH 44.32（10.4% PASS）vs 49.36（23.0%），**NormL1(3q) 0.2355 vs 0.6068（−61%）**，与 3-runs 数值稳定一致（非种子噪声）；all 臂 BeL 25.60 与 P1 静态轨逐位一致（协议自检）。用户决策采纳 collision_only 为忠实轨默认（方法依据：L2151-2154 机制原文 + 物理自洽，非单纯追结果；校准轨 paper_public 不动）。_set_fidelity_params 已切换；4 个 _fidelity 模型重训中（保留 R68d 读法），随后重跑 Fig.6/7（静态轨）+ Fig.8 + Fig.11/12。残留缺口：BeL 仍过冲（20.17 vs 13.71），为下一轮排查对象（Beta 峰窗碰撞集中特性）。

**R68e 全量重跑完成（2026-08-19）**：4 个 _fidelity 模型在 collision_only 下重训完毕（8-17，后10−前10 全正：LB +163.4 / HB +595.8 / LP +378.3 / HP +975.4）；随后全管线重跑（logs/r68e_fidelity_allfig.log，fidelity 轨、fig67_track=static、1000sf×10runs、seed=42、figures 6,7,8,11,12，8-19 00:48 完成）。时间线自检：Fig.8 于 8-18 上午加载 8-17 重训模型评估（早于 Fig.11/12 in-run 重训覆盖 .pt）。终版对照——**Fig.6/7 vs MCG**（论文口径映射）：BeL peak +20.17%（13.71，err 47.1%）、BeH peak +84.99%（100.0，err 15.0%）、PoL overall +6.62%（8.68，err 23.7%）、PoH overall +44.06%（40.13，**err 9.8% PASS**）；vs SCG：+48.78/+309.26/+32.66/+113.19%（论文 18.29/约500/12.97/88.06）。**Fig.8**（agent 轨 10 runs）：LB +10.79% / LP +6.97% / HB +19.97% / HP +17.68%，SCG 四场景全部最低（论文 "up to 24.02%"）。**Fig.11/12**：PPO 四场景全部上升（+247.8 / +474.1 / +838.6 / +1506.2）且终值全部高于 DDQN（5005.6>4014.5 / 5632.2>4677.9 / 14520.4>7503.5 / 19400.9>10885.0），符合论文收敛性定性结论。注：Fig.6/7 管线值与 p54 探针略有差异（PoL 6.62 vs 7.54、BeH 84.99 vs 89.93；BeL 20.17 逐位一致）——管线与 make_sim 探针构造路径不同，同协议已在 10-runs 复核中验证稳定。残留缺口不变：BeL 过冲（20.17 vs 13.71），下一轮排查 Beta 峰窗碰撞集中特性。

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

### 3.6 R67c Fig.9b cap_first 决策与 SCG 基线根因（2026-08-06）

**（a）Fig.9b 丢弃顺序：cap 截断先行（REVERT of P2.3）**

问题：生产配置（P2.3，先 stale 丢弃后 cap 截断）下 es_cl@60k 增益 Beta +71.85% < Poisson +73.58%，与论文 82.22% > 70.29%（L2178-2183）方向相反，且 Beta 缺口 −10.4pp。

证据链（全部诊断不改生产代码，先验证再改）：
1. `tools/r67c_fig9b_decomposition.py`：带计数器的调度器副本与生产 `_simulate_tsn_scheduler` 在同一 arrivals 下 success/injected/arrived/discarded 逐位一致（工具可信），随后做丢弃路径分解（gate/stale/cap）。
2. `tools/r67c2_pipeline_variant.py`（生产全链路，1000sf × 2 trials × 12 注入点 × 2 场景组 × 2 分布，`logs/r67c2_pipeline_variant.json`）：cap_first 在**全部 12 个注入点**恢复 Beta>Poisson；@60k Beta 81.61%（距论文 −0.61pp）、Poisson 75.43%（+5.14pp）；cl_la 两组 AoS≡CQF 保持逐位 0.00。
3. 生产 `fig910.py` 回退后与计数器副本 CAP_FIRST=True 逐位等价（aos_cqf 与 cqf 均 EQUIVALENT）。

论文依据：L1960-1961 "no cache in each switch" 的字面语义 = 发送队列满时在 cycle 边界丢弃新到达者（cap 先行）。P2.3 的"先释放 stale 槽位再处理溢出"是解释性推断而非论文原文；决策依据 = 明文字面读法 + 全管线对照证据，不是对 82.22% 的拟合。

已知代价（登记，不追赶）：Fig.10(d) psfp_metered 利用率改进扩大至 79.63%(Beta)/74.86%(Poisson)@60k（论文 "up to 50%"，P2.3 时已为 70.6/73.1%，本已过冲）；Poisson@60k 残留 +5.14pp。生产重跑：`archive/scripts/run_r67c_fig910_rerun.bat`（--figures 9-10，1000sf × 10 trials），重跑前 pkl 备份于 `results/backup_pre_r67c_capfirst/`。

**（b）SCG 基线根因：解码差距主导（推翻时延假设）**

Stage 1（`tools/scg_loss_decomposition.py`，200sf，`logs/scg_loss_decomposition.json`）：beta_light 下 SCG 相对 MCG 的损失 = 解码差距 267 流（SCG decoded 738 vs MCG 1005）> 截止期差距 145 流（全部 ES）；poisson_light 同构（315 vs 141）。轻载几乎无碰撞而差距仍在，证明根因是 repetition 而非碰撞：SCG 单次解码（repetition=1），MCG 有 K-repetition 独立信道重抽（K=4/3/2/1/CG）。论文 L2143-2147 把 SCG 劣势只归因于时延，与 R67 网关乘数同属"早期无论文依据简化"的强信号。解析侧：仅到达 slots 0-3 时截止期因子封顶 SCG/MCG=0.8125，仍够不到论文隐含 0.96；"到达铺满 0-7 slots + 单偏移惩罚"组合的解析上限 ≈0.9625 与论文精确吻合。

V1 变体（用户决策，先跑）：SCG 获 MCG 对等 K-repetition 解码（K(slot s)=4−s，CTU 固定、只重抽信道，Round 7 语义），时延模型不变，不动生产代码，单独重算 vs-SCG（`tools/scg_v1_decode_parity.py`，全量 1000sf × 4 cases 完成，`logs/scg_v1_decode_parity.json`）：

| 案例 | SCG/MCG（生产口径） | krep/MCG | vs-SCG 生产 % | V1 primary % | 论文隐含 % |
| --- | --- | --- | --- | --- | --- |
| beta_light | 0.580 | 0.822 | 75.17 | 23.71 | 18.29 |
| poisson_light | 0.591 | 0.803 | 80.76 | 33.18 | 12.97 |
| poisson_heavy | 0.451 | 0.699 | 197.36 | 91.65 | 88.06 |
| beta_heavy | 0.400 | 0.641 | 235.79 | 109.74 | ~600（粗略读图） |

判定：**解码对等是必要条件但非充分**。(1) 四案例比值全面大幅抬升（light 0.58-0.59→0.80-0.82，与跑前预测 ~0.82 吻合），确证解码差距为主导损失；(2) light 仍够不到论文隐含 0.96。解析上到达铺展（slots 0-3→0-7 把截止期因子封顶从 0.8125 抬到 ~0.9625）看似是第二因子，但**不构成合法下一步**：Case 1（slots 0-7）到达模型 2026-07-10 已全局测试并被拒绝（NormL1 0.7136→1.8361，四场景全部恶化，见 `simulation_v4._create_flow` 注释）；仅对 SCG 单边铺展则无论文依据（同一流量模型喂所有基线）。(3) poisson_heavy 已贴近论文（91.65 vs 88.06）；(4) beta_heavy 反向远离（论文隐含比值 0.37 低于我方生产值 0.40，即论文 heavy-Beta 下 SCG 崩塌得更狠），因 ~600% 为粗略读图值，仅登记不追赶。剩余可查的论文忠实杠杆：SCG 时延记账（单偏移语义 vs Round 15 的 slot_index 公式），待用户决策。

**（c）V1 采纳进生产（用户决策 2026-08-06）**

实现：`mcg_gf_noma_v3._process_scg_gf_common` 在首解通过后新增 K-repetition 循环——K(slot s) = num_slots − s（slot0→4 / slot1→3 / slot2→2 / slot3→1，与 MCG 静态 max_repetitions=4/3/2/1 逐位对应），CTU 固定、每轮只重抽信道增益（Round 7 语义，碰撞不救），成功记 repetition=rep；**时延记账刻意不变**（`_scg_latency_slots` = wait + slot_index + 1），因论文 L2143-2147 只把 SCG 劣势归因于时延，SCG 相对 MCG 的劣势必须保留在时延侧。`simulation_v4.py` 三处加 SCG 框架 RNG 隔离（agent 路径、静态路径、end-to-end 对照路径：SCG 块前保存 np.random 状态、块后恢复），使 SCG 额外 RNG 抽取不泄漏进后续流量生成。

对照验证（`tools/scg_v1_adoption_control.py`，seed=42；`logs/scg_v1_adoption_compare.json`）FINAL VERDICT PASS：(1) poisson_light、beta_heavy 两案例 GB/MCG/flow_counts 与"隔离已加+旧 SCG"基线逐位一致（主目标无损、隔离生效）；(2) SCG 成功数 +110/+102（K-rep 生效）；(3) 新生产 SCG 与 V1 诊断逻辑逐位等价（200sf × 2 案例、1961/9850 流、0 mismatch）。泄漏探针（`tools/scg_leak_probe.py`）：plain / poisoned-SCG / plain-again 三通道总量与状态哈希全同（gb=479/mcg=444/scg=362，first_diff 全 None）——正确播种下管线完全确定，隔离语义正确。

调试教训（登记）：首轮对照失败的根因不是泄漏，而是对照工具在 `make_sim` 之后才播种——`FlowGenerator._generate_devices` 在 make_sim 内消耗 np.random 采样设备位置/路径损耗，设备布局依赖未播种历史；修复为 seed 先于 make_sim（与生产 `seed_all` 位置一致）。另外隔离本身改变 RNG 流，基线必须在"隔离已加+旧 SCG"状态重测（git patch revert/reapply 工作流，补丁备份 `../scg_krep_r67c.patch`）。

生产重跑与核验：`archive/scripts/run_r67c_fig678_rerun.bat`（--figures 6-8 --skip-training --config-track calibration --num-subframes 1000 --eval-runs 10 --seed 42，经 schtasks R67C_F678，EXITCODE=0，14:02→14:33），重跑前 pkl（含已核验 cap_first fig9_10）备份于 `results/backup_pre_r67c_scg_v1/`。核验（`tools/r67c_scg_v1_rerun_verify.py` + `verify_results.py`，`logs/r67c_scg_v1_rerun_verify.log`）：

1. **vs-MCG 主目标保持**（官方口径，旧→新）：BeL 15.25→14.36（PASS，论文 13.71）、PoL 8.65→8.90（PASS，论文 8.68）、PoH 43.08→43.48（PASS，论文 40.13）、BeH 76.60→76.73（原有 FAIL，论文 ~100 粗略读图）。totals 口径偏差 ≤0.9pp——与旧 pkl 非逐位一致属预期：隔离改变了相对旧（无隔离）生产的 RNG 流，对照测试的逐位保证是"新代码 vs 隔离已加+旧 SCG"，不是 vs 旧 pkl。
2. **vs-SCG 全面收敛**（旧→新，官方口径）：beta_light peak_scg 77.49→**30.55**（论文 18.29）、poisson_light overall_scg 80.76→**31.62**（论文 12.97）、poisson_heavy overall_scg 197.36→**115.15**（论文 88.06）、beta_heavy peak_scg 500.27→**314.42**（论文 ~600 粗略读图，按登记预期反向远离）。生产 SCG 增益稳定为 ×1.37-1.39（四案例 per-run 变异 1-2%）；light 落在 V1 诊断预期附近（totals 口径 26.45 vs 预期 23.71、31.62 vs 33.18），heavy 高于 V1 的单次 kappa 折算点估计（143.03 vs 109.74、115.15 vs 91.65）——kappa 折算是单 run 近似，生产才是真 K-rep 在新流上的实测。残留结构性缺口：light SCG/MCG=0.83-0.90 vs 论文隐含 0.96，登记不追赶（除 SCG 时延记账语义外已无论文忠实杠杆）。
3. **fig8**：proposed vs MCG = 13.38/8.67/23.10/16.88%，四场景全部保持论文 "≤24.02%" 区间；AoS≡CQF 逐位成立；SCG 基线增强（+983～+1871 流）后仍是四场景中 6 方案最低；MCG/proposed 变化 ≤33 流（隔离下主方案近似不变）。
4. **carry-forward**：fig5 diff=0、fig9_10 diff=0（cap_first 成果无损）、fig11_12 数值 diff=0（仅 4 处 agent 对象引用）。

## 4. GAP-5 教训（配置漂移事故复盘）

R65 之前，Fig.8 路径内联复制了一份校准参数，漏掉 `gb_polling` 与 `gb_failure_filter` 两个键，导致 Fig.8 实际运行在"混合配置"（light polling 落回默认 4.0≠1.25，heavy filter 落回默认 all≠collision_only）而长期未被发现。R65 修复为单一事实源 `_set_calibration_params(params, scenario)`，R66 生产数据证实修复有效：Fig.8 heavy 过冲由 +64.5/+49.0 收窄至 +58.5/+43.5。教训：**任何场景自适应参数必须在唯一函数中定义，所有图共用；新增参数键时必须检查全部调用点**。

## 5. 剩余差距与下一步（结果轨）

按影响加权排序：

1. **~~Fig.8 heavy 过冲 + BeH 欠冲（同源假设）~~ → 已解决（R67），遗留方向性观察**：过冲根因 = 无论文依据的网关容量乘数（heavy=4/light=2），已恢复论文明文字面值 mult=1（见 §3.5），四场景落入论文 ≤24.02% 区间。R66 "同源假设"废弃——BeH 是 5G 侧指标，与 TSN 网关容量无关，两者是独立问题。遗留观察：论文 "especially Poisson" 而我方 heavy 为 BeH 22.77 > PoH 17.01，排序与论文措辞相反；因两者均在论文声明区间内，且不存在可调的论文依据旋钮，仅登记不追赶。
2. **~~Fig.9(b) Beta 缺口~~ → 已关闭（R67c cap_first 生产重跑核验 PASS）**：方向反转引入点 = P2.3 顺序（stale→cap），恢复 Round 18 顺序（cap→stale）后全管线变体在 12/12 注入点恢复 Beta>Poisson（见 §3.6a）。生产重跑（1000sf × 10 trials，`logs/r67c_fig910_rerun.log`）核验 PASS：es_cl Beta>Poisson 保持全 12/12 注入点，@60k Beta +82.92%（论文 82.22%）、Poisson +75.32%（论文 70.29%）；cl_la AoS≡CQF 逐位保持（maxdiff=0.0000）；carry-forward 核验 fig5/fig6_7/fig8 diff=0、fig11_12 仅 agent 对象引用差异（real_diff=0）。残留：Poisson@60k +5.03pp，登记不追赶（Fig.10(d) 利用率过冲未在生产重跑复现，见 §5-5）。
3. **~~SCG 基线~~ → V1 已采纳进生产并核验（R67c），残留登记为结构性缺口**：vs-SCG light 75-81%（论文隐含 13-18%）的根因 = SCG 单次解码（repetition=1）vs MCG K-repetition 的解码差距（主导，267 vs 145 流），推翻原"时延主导"假设；论文 L2143-2147 只把 SCG 劣势归因于时延。采纳后生产核验（§3.6c）：vs-SCG 全面收敛——beta_light peak_scg 77.49→30.55（论文 18.29）、poisson_light overall_scg 80.76→31.62（论文 12.97）、poisson_heavy overall_scg 197.36→115.15（论文 88.06）、beta_heavy peak_scg 500.27→314.42（~600 粗略读图，按登记反向远离）；vs-MCG 主目标保持（3q PASS 不变）；fig8 四场景保持 ≤24.02% 区间、SCG 仍为 6 方案最低。残留：light SCG/MCG 0.83-0.90 vs 论文隐含 0.96，以及 heavy vs-SCG 高于 V1 点估计的部分，均登记为结构性缺口不追赶——原"V2 到达铺展"候选已作废（Case 1 slots 0-7 被 2026-07-10 全局测试否决，SCG 单边铺展无论文依据），除 SCG 时延记账语义复核外已无论文忠实杠杆。
4. **BeH 5G 侧专项（B4）→ 已按 R68 修复（2026-08-14），权衡登记**：GB 成功率密度倒置的根因 = partial_sic 残差系数（无论文依据）。替换为 Algorithm 2 字面 full_sic 后 BeH 92.17（−7.8pp，脱离深 FAIL），代价是 BeL 8.70 / PoH 54.80 过冲与 Fig.8 heavy_beta +30.11% 破上限。R68c 探针进一步证明：统一字面配置（零场景旋钮）静态轨即达 BeH 97.36——BeH 缺口本质上是校准轨 light 侧拟合旋钮与 heavy 目标冲突的产物，方向性出路是统一字面物理 + 能学习的字面 CMA-PPO（**已由 R101 实现，见条目 11**），而非继续调校准旋钮。
5. **Fig.10(d) 仍开放（口径已定，R68b；R69 复核）**：psfp_metered 相对改进在数学上坍缩为 Fig.9(b) 成功数增益（~82%），与论文 "up to 50%" 不可兼得；2026-08-15 起生产口径切为 queue_occupied（绝对量级匹配论文：CQF ~44% vs AoS ~85%@60k），@60k 相对改进 +94.5%(Beta)/+73.6%(Poisson) 仍超 "up to 50%"——按登记读法 "up to 50%" 指 ~30k 中段工作点而非 60k 端点。R69（2026-08-19，`tools/p87_final_alignment.py`）以数字化论文参考全面复核两模式：queue_occupied 全面占优（es_cl CQF 误差 3.1-4.6% vs psfp_metered 26-43%；cl_la 0.7-2.2% vs 29-44%），R68b 口径维持。残留：es_cl AoS 利用率水平偏低 ~8-9pp（论文 99.6→88.5 递减，复现 84.6-87.9 平坦）——无论文公开旋钮，登记不追赶。（cl_la 恒 100% 部分已由 R70 解决，见条目 8。）
6. **~~Fig.10(a)(b) 时延系统性偏高 ~480µs~~ → 已修复（R69，2026-08-19）**：根因 = 复现把时延从 5G 侧生成时刻起算（含 flow.aos），而论文实验只扫 "TSN-side injected flows"（L2163-2164），时延仅含 TSN 侧（网关排队 + CQF 1 周期对齐 L980-983 + 跳数转发 Eq.10）。`fig910.py::_actual_tsn_latency_us` 改为 (转发时隙 − 网关到达 + 跳数 + 1 对齐时隙) × t_slot 后：cl_la 686-728µs（论文 627-742）、es_cl 575-608µs（论文 548-655），逐曲线平均误差 2.6-4.4%。交叉证据：面板(a)−(b) 偏移 ≈ 跳数差（92µs ≈ 0.74 时隙）而非 aos（~560µs）；面板(b) AoS−CQF 差 ~0.16 时隙（修复前复现 223µs）。生产 pkl 的 Fig.10 输出待重跑更新（登记于 `assumptions.py::R69_FIG910_LATENCY_AND_LABELS.production_impact`，重跑范式同 §6 `archive/scripts/run_r67c_fig910_rerun.bat`）。
7. **~~"复现 Beta/Poisson 互换" 假设~~ → 已证伪并纠正数字化参考（R69，2026-08-19）**：P73-P78 曾诊断"复现的 Beta/Poisson 与论文系统性互换"。P83-P86 证据链推翻该假设——问题在**数字化参考的标签**而非复现代码：(1) 矢量虚线模式分析（`tools/p83_fig9_dash_patterns.py`、`p84_fig9_all_objects.py`）：实线曲线为单长对象/近连续段，虚线为短段+规律间隔；fig9a 中单长红色实线对象恰覆盖**下方**红曲线（val 4721..18225），即 p77/p78 标为 "poisson" 的那条；(2) 图例高清裁剪 + 浏览器目视（`tools/p86_fig9_legend_hires.py`）：图例四行依次为 "CQF, Beta"=红实线圆点、"AoS+CQF, Beta"=蓝实线叉号、"CQF, Poisson"=红虚线圆点、"AoS+CQF, Poisson"=蓝虚线叉号 ⇒ **Beta=实线，Poisson=虚线**。物理自洽：均匀 Poisson 使网关队列稳定贴近容量（@60k 成功 ≈24k），突发 Beta 在峰值子帧过载丢弃（≈18k）——与复现产出一致。修正标签后全曲线对齐（`tools/p87_final_alignment.py`）：Fig.9 成功数 cl_la 平均误差 1.1-2.5%（四条曲线全部）、es_cl 2.3-7.6%。复现的 `_arrival_counts`（Beta=突发 beta 形状多项式、Poisson=均匀）**从未改过且正确**。残留不追赶项：es_cl Beta CQF @10k −21.3%（复现 5204 vs 论文 6610）及尾部形状（复现 60k 回落 8016 vs 论文升至 8822）。
8. **~~Fig.10(c) cl_la 利用率恒 100%~~ → 已由 R70 标定尾部解决并采纳为生产默认（2026-08-21）**：P88 探针证实该残留是结构性的（stratified_frame 核心年龄 0-9 + gw_wait≤2 + 跳数+1 恒满足 16 时隙 CL deadline ⇒ 零超期）。经用户确认"由结果反推的合理假设"可采纳（前提：合理性验证充分），R70 引入**解析标定的 CL AoS 尾部**（`stratified_with_tail` 重写）：A 带 = 1.8% CL 流 aos=15−hop（过门控、gw_wait≥1 才超期——失效率随负载自然增长，无额外旋钮）、B 带 = 2.6% CL 流 aos=17−hop（被 AoS 门控拦截、CQF 注入必失败）。合理性五重论证：机制公开（Eq.2/Algorithm 3/L2209-2212）、量级由论文自身数字化图钉死（Fig.10(c) CQF miss 1.7→2.4%、AoS miss 0.1→1.0%，非自由调参）、物理一致（L261-266 GB 轮询 4ms > CL 2ms deadline）、单尾部同时解释 4 组现象、解析标定非网格搜索。P89 交叉验证（`tools/p89_fig10c_tail_calibration.py`，1000sf×2 trials，logs/p89_fig10c_tail_calibration.json）：fig10c 平均误差 1.45→0.46pp（恒 100% 直线变为论文同款缓降，CQF 复现 98.4→97.63 vs 论文 98.3→97.6）、fig9a 1.77→1.02%、其余面板变化 ≤0.04、综合 3.52→3.23；预注册判据 C1 差 0.01pp（0.99 vs 1.0，2-trial 噪声内）C2/C3 PASS，按实质采纳。生产变更：`DEFAULT_FIG910_ASSUMPTION_PROFILE` 切换为 `fig910_aos_tail`（原 `fig910_aos_tail_candidate` 更名），`fig910_public` 保留为无尾部消融；`tools/desktop_full_repro.py` 同步去除陈旧 psfp_metered/stratified_frame 显式覆盖。残留：Fig.10(c) AoS 尾部水平 +0.7pp（复现 99.7 vs 论文 99.0 @60k），消融 c2 证明无更优参数，登记不追赶。假设登记 `reproduction/assumptions.py::R70_CL_AOS_TAIL_CALIBRATED`。
9. **~~忠实轨 BeL 过冲（20.17 vs 13.71，R68E queue 的"Beta 峰窗碰撞集中"排查）~~ → 已由 R72/P94 关闭为论文侧内部张力（2026-08-22）**：真实的论文 Fig.5（page-11 左栏；注意 p75/p79/p80 曾误抓 Fig.6 双面板，R72 已更正溯源）数字化对照复现到达模型——Beta 实线峰 19.71（模型 M·ρ_max/T_sub=20.79）@ τ=0.402（模型 0.40），Poisson 茎高中位 11.78（论文自述 w=10，墨迹密度生存函数法），峰/水平比 1.67（模型 2.08）。**判定：复现到达模型忠实于论文自己的 Fig.5**；论文 L2151-2154 "碰撞在 Poisson 场景更常见"与其自己的到达图矛盾（Beta 峰 ~1.7-2× Poisson 水平 ⇒ Beta 峰窗碰撞算术上必然更多）。登记为论文内部张力，到达模型不动，BeL 残留重归类为论文侧。证据：`tools/p94_fig5_arrival_calibration.py` + `logs/p94_fig5_arrival_calibration.json`；登记 `assumptions.py::R72_PRE_RETRAIN_AUDIT`（同条目还包含 R71 超参接线审计、start offset 约定关闭、SCG 时延语义复核关闭）。

10. **~~Fig.6/7 绝对量级：light 侧 ~35-40% 缺口~~ → 已由 R76 采纳解决（2026-08-24，fc=2.5GHz / NR n41）**：原发现（R75/P96）：heavy 绝对值吻合、light 缺口 35-40%、失败 100% 纯噪声极限（P97A）。经 P97B/c/P98 探针链（含 P97B heavy-伪影撤回）与 P97d 10-run 确认（五判据全过，BeH=100.61%）后，用户选 (a) 采纳：载频假设 3.5→2.5GHz（NR n41，IIoT 标准频段，+2.94dB，Table III 全字面保持）。重跑核验（两轨）：校准轨 BeL 12.15/BeH 110.56/PoL 9.28/PoH 46.46%（论文 13.71/~100/8.68/40.13），**绝对峰 light 13.1/14.7、heavy 12.9/27.2（论文 ~15/~17 与 ~12/~24）——绝对缺口双端闭合**；忠实轨 BeL 13.09%（err −4.5%，该轨历史最佳）。历史脉络：首次用原始 PDF（archive/paper_versions）+500dpi 渲染对 Fig.6 做**绝对量级**验证（此前只对齐比率，T3-1 注明确说过"论文绝对纵轴值无法从文本确认"）。结果：**heavy Beta 绝对值与论文吻合**（repro/paper：MCG 12.38/~12、GB 22.70/~24——碰撞+Eq.9 干扰+K-repetition 物理首次获绝对级验证）；**light Beta 缺口 ~35-40%**（MCG 9.63/~15、GB 10.56/~17，到达峰同为 20）。损失分解：light 峰无碰撞设备 ≈14.8，论文 SINR 损失 ≈0%、复现 ≈35%——论文模式 = 噪声极限(light)/干扰极限(heavy) 分野，复现 light 停在由未公开工作点（Eq.7 λ 常数 × 噪声解释）决定的噪声地板上（历史上只按相对目标校准过，Round 44/51/53）。P97 候选（用户门）：解析标定 SINR 工作点使 light MCG 峰 ≈15/20，验证 heavy 绝对值与四比率目标同时保持。证据 `tools/p96_fig67_absolute_validation.py` + `logs/p96_fig67_absolute_validation.json`；登记 `assumptions.py::R75_ABSOLUTE_VALIDATION`。

11. **~~校准轨 light 侧场景旋钮（K1/K2/K3）~~ → 已由 R101 全撤（2026-08-26）**：P100 消融（arm A=三旋钮栈 / B=K2+K3 / C=K1+K3 / D=零旋钮，官方窗口口径——Beta 理论峰 0.4*N、Poisson 实际 argmax、±5 子帧）证明三旋钮为耦合系统：部分移除更差（B/C 臂 BeL/PoL 恶化），但 **D 臂零旋钮与 A 臂打平**（BeL 逐位=忠实轨登记值 13.09）——K1/K2/K3 是 R59 时代 fc=3.5GHz 的阻尼产物，fc=2.5GHz（R76）新工作点下已失效。P101 预注册评估（判据 G1-G5 于提交 87e8008 锁定后再跑）：Stage A 两 light 校准智能体字面物理重训（上升收敛 beta +5.0% / poisson +4.4%）；Stage B/C 全管线重跑（1000sf × 10 runs，seed 42）。裁定 G1/G2/G3/G4a/G4c/G5 全 PASS；G4b heavy_beta 字面 miss 0.04pp 经 P101b-B0 法证关闭（复现 R78 运行环境后四个登记 gb_eff 逐位复现，delta=0.0pp）——根因是 `run_fig8_schemes` 缺 R67c 级场景段 RNG 隔离（gb_enhanced 抽流使场景段耦合，重训 light 智能体改变进入 heavy 段的流），属测量伪影非回归；RNG 隔离修复随 R101 采纳（末方案后恢复 `rng_state_before_schemes`），P101c 正向证明固定 harness 下 heavy 对 light 状态 EXACT 不变。修复后 Fig.8 典范值：light 10.20/9.18、heavy 13.97/10.14（G2 带保持，取代 R78 未修复 harness 登记值）。**战略效果：校准轨不忠实面归零**，两轨差异只剩 RL 训练方法。撤销前 light 模型备份 `models/backup_pre_p101/`。登记 `assumptions.py::R100_P100_CALIBRATION_KNOB_ABLATION` / `R101_P101_FULL_KNOB_REMOVAL_ADOPTED`。

12. **~~R114 观测语义分裂（训练端到端 vs 评估 GF-only）~~ → 已修复并重跑两轨 Fig.8（2026-08-28），附带 fig67 轨道协议偏差纠正（R116）**：训练路径用端到端 `_paper_e2e_successful_flows` 覆盖 cg_stats（含跨子帧 orphan GB 成功，可致 failed_flows<0，实测 15% 子帧），而 Fig.6/7 agent 评估与 Fig.8 评估路径直接读 GF 阶段解码计数——同一状态特征在训练/评估两种语义下 45-69% CG-子帧不一致。修复：共享 helper `_apply_e2e_observation_override`（simulation_v4.py）统一全部观测消费方（训练 / Fig.6/7 agent 评估 / Fig.8 / r67 诊断），failed_flows 改为非负构造。**注意：生产 Fig.6/7 为 static 轨（R68e/R102 登记协议），其指标经 `fig67_success_count` 从流/结果对象计算、不经 cg_stats，故 R114 对生产 Fig.6/7 数值为零影响**；受影响的是 agent 在环的 Fig.8（两轨已重跑）与诊断用 agent 轨 Fig.6/7。首次重跑误用 CLI 默认 agent 轨再生 fig6_7（值变 61.34→67.93/63.72 系轨道切换伪影，已撤回），R116 按登记协议 `--fig67-track static` 纠正重跑：校准轨 static 逐位复现 R102 锚定值（11.28/61.34/7.19/47.29），忠实轨 static 16/16 数组与校准轨逐位一致（R103 对等性成立），并顺带把忠实轨 pkl 中陈旧的 pre-R102 static 段（6.87/46.46）刷新至锚定状态。verify 终态：BeL 13.09 PASS / BeH 110.56 PASS / PoL 7.19 PASS / PoH 47.29 WARN +7.16pp（与修复前登记验证状态一致）。模型未重训（训练路径非负 failed 修正仅影响未来重训）。证据 `logs/r114_fig67_static_{calibration,fidelity}.log`、`logs/r114_verify_after_static_fix.log`；登记 `assumptions.py::R114_CG_STATS_OBS_SEMANTICS_SPLIT` / `R116_R114_RERUN_FIG67_TRACK_CORRECTION`。

13. **~~run_all 全管线参数与生产登记协议漂移~~ → 已修复（R117，2026-08-28）**：全管线复现入口 `run_all.bat`/`run_all.sh` 相对登记协议过期：(1) 缺 `--fig67-track` → CLI 默认 agent（R30），而登记生产协议为 static（R68e/R102/R116），任何整线重跑都会静默把 fig6_7 切到 agent 轨（61.34→67.93 类伪影）；(2) 误传 `--fig910-assumption-profile fig910_public`（无尾部消融）与 `--gateway-aos-model stratified_frame`，覆盖 R70 生产 profile `fig910_aos_tail`（stratified_with_tail 标定尾部，两发布 pkl 均用此）；(3) `run_all.sh` 还误传 `--utilization-mode psfp_metered`，覆盖 R70/R68b 的 `queue_occupied` 口径。修复：两脚本补 `--fig67-track static`、切 `fig910_aos_tail`、删除 gateway/利用率显式覆盖；`tools/desktop_full_repro.py` stage1/stage4 同步补 `--fig67-track static`；`verify_results.py` `check_config` 新增三项协议校验（fig67_track==static / fig910_assumption_profile==fig910_aos_tail / utilization_mode==queue_occupied），两轨 pkl 实测 [OK]；三处 CLI help 文本同步（--fig67-track / --fig8-track / --config-track 陈旧表述）。**对已发布结果零影响**（pkl 已含正确协议，见 §7），影响仅限未来重跑。登记 `assumptions.py::R117_RUNALL_PROTOCOL_SYNC`。

14. **工具/文档口径同步（R118，2026-08-28，全部零结果影响）**：复查 `tools/` 与 `docs/` 时发现 5 项工具级/文档级过时项，全部修复：(1) `tools/fidelity_track_control.py`（`desktop_full_repro.py` stage3 调用方）R68e 后 Poisson 判分仍用 paper_peak 窗口对比 overall 目标（8.68/40.13）——新增 PAPER_METRIC 映射（beta=peak/poisson=overall）并用于 NormL1(3q) 与汇总表，peak/overall 原始值保留；历史 JSON 快照原样保留；(2) `tools/r66_result_diagnosis.py` 硬读 `psfp_metered` 键（R68b 后生产口径 `queue_occupied` 会 KeyError），改为按可用口径键输出；(3) `tools/p90_production_verify_r70.py` 使用错误 config 键名导致显示 None，改为 `utilization_mode` 与 `fig910_assumption_profile.gateway_aos_model`；(4) `tools/r68d_fig67_agent_track.py` / `tools/diagnostics/scan_eta_flowmix.py` docstring 补 R68e 判分口径注（数值证据原样）；(5) `docs/dual_track_statement.md` 头部修订历史补 R102-R117。**对生产代码、两轨 pkl、模型、登记数值零影响，无需重跑**（py_compile 5 文件 OK；48 单元测试通过）。登记 `assumptions.py::R118_TOOLING_CALIBER_SYNC`。
15. **R114 修复后重训闭环（R124，2026-08-29）**：R114 登记时"模型未重训，训练路径修复仅影响未来重训"——本轮按生产协议重训 4 个 calibration 模型（train_cmappo_aligned.py --episodes 300 --subframes 1000 --profile paper_public --seed 42）并重跑 Fig.8/11/12，完成闭环。**Fig.8（10 runs 均值，对照=R114 修复后评估语义+旧模型，仅重训一个变量）**：GB_eff light_beta +10.08→+11.10(+1.02pp)、light_poisson +8.87→+8.11(−0.76pp)、heavy_beta +13.36→+12.54(−0.82pp)、heavy_poisson +9.71→+8.73(−0.99pp)；vsSCG +52.71→+48.80(−3.91pp)、+51.00→+51.27(+0.27pp)、+114.58→+112.44(−2.14pp)、+79.00→+77.37(−1.63pp)；SCG 绝对幅度 dSCG=0 全部（静态方案零扰动，RNG 隔离有效）；四场景仍全在论文 ≤24.02% 区间。**Fig.11/12（300ep 曲线，对照=R114 修复前代码）**：CMA-PPO final 6091.8→6165.9 / 6905.6→6929.9 / 18873.6→18989.9 / 24936.2→25111.7（+0.4%~+1.2%，四组一致上升）；DDQN final ±1.0% 内基本持平；曲线收敛段一致、早期探索段正常波动（max|diff| 346~1237）。结论：R114 修复影响整体 ≤1.2%，论文结论方向不变（GB 有效性、vsSCG 优势、PPO 胜出 DDQN），R114 "整体偏移小"判断成立，train-eval gap 已收敛。新结果存独立 pkl `results/paper_figures_results_retrain_cal.pkl`（生产 pkl 未动）；是否采纳为新生产版由用户决定。证据 `logs/retrain_r114fix_{light_beta,light_poisson,heavy_beta,heavy_poisson}.log`、`logs/retrain_r114fix_fig8.log`、`logs/retrain_r114fix_fig11_12.log`、`tools/_retrain_compare.py`、`tools/_retrain_compare_curves.py`；登记 `assumptions.py::R124_R114_FIX_RETRAIN_CLOSURE`。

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
- R67c 诊断与决策：`tools/r67c_fig9b_decomposition.py`、`tools/r67c2_pipeline_variant.py`、`logs/r67c_capfirst.json`、`logs/r67c_quick.json`、`logs/r67c2_pipeline_variant.json`、`archive/scripts/run_r67c2_pipeline.bat`
- R67c SCG 根因与 V1：`tools/scg_loss_decomposition.py`、`logs/scg_loss_decomposition.json`、`tools/scg_v1_decode_parity.py`、`logs/scg_v1_decode_parity.json`（全量）、`archive/scripts/run_scg_v1_decode_parity.bat`
- R67c SCG V1 采纳进生产：`tools/scg_v1_adoption_control.py`（对照工具）、`tools/scg_leak_probe.py`（泄漏探针）、`logs/scg_v1_adoption_baseline.json`、`logs/scg_v1_adoption_compare.json`（FINAL VERDICT PASS）、`logs/scg_leak_probe.json`、K-rep 补丁备份 `../scg_krep_r67c.patch`
- R67c cap_first 生产重跑：`archive/scripts/run_r67c_fig910_rerun.bat`、`logs/r67c_fig910_rerun.log`；重跑前 pkl 备份 `results/backup_pre_r67c_capfirst/paper_figures_results.pkl`
- R67c fig6_7+fig8 生产重跑（SCG V1 采纳后）：`archive/scripts/run_r67c_fig678_rerun.bat`、`logs/r67c_fig678_rerun.log`（schtasks R67C_F678，EXITCODE=0）；重跑前 pkl 备份 `results/backup_pre_r67c_scg_v1/paper_figures_results.pkl`（含已核验 cap_first fig9_10）；核验 `tools/r67c_scg_v1_rerun_verify.py`、`logs/r67c_scg_v1_rerun_verify.log`、`logs/r67c_verify_new.log`、`logs/r67c_verify_backup.log`（verify_results.py 新旧对照）
- 假设登记册：`reproduction/assumptions.py`（`R67_FIG8_FIX`、`R67C_CAPFIRST_FIG9B`、`R67C_SCG_ROOT_CAUSE`、`R68_FULL_SIC_ADOPTION`、`R68B_FIG10_UTILIZATION_SWITCH`、`R68C_GF_COLLISION_MECHANISM_ARGUMENT`）
- R114 观测语义修复与 R116 fig67 轨道纠正：`results/backup_pre_r114/`（修复前 pkl 备份）、`tools/r114_semantic_split_probe.py`、`tools/_r114_compare_metrics.py`、`logs/r114_fig67_static_calibration.log`、`logs/r114_fig67_static_fidelity.log`、`logs/r114_verify_after_static_fix.log`
- R124 重训闭环（2026-08-29）：重训前模型/pkl 备份 `models/backup_pre_retrain_r114fix/`、`results/backup_pre_retrain_r114fix/`；训练日志 `logs/retrain_r114fix_{light_beta,light_poisson,heavy_beta,heavy_poisson}.log`、图段日志 `logs/retrain_r114fix_fig8.log`、`logs/retrain_r114fix_fig11_12.log`；新结果 pkl `results/paper_figures_results_retrain_cal.pkl`（fig8+fig11_12 段，生产 pkl 未覆盖）；对比工具 `tools/_retrain_compare.py`（Fig.8）、`tools/_retrain_compare_curves.py`（Fig.11/12）；登记 `assumptions.py::R124_R114_FIX_RETRAIN_CLOSURE`
- R117 run_all 协议同步（2026-08-28）：`run_all.bat` / `run_all.sh` / `tools/desktop_full_repro.py`（补 `--fig67-track static`、切 `fig910_aos_tail`、去除 gateway/利用率显式覆盖）；协议校验 `verify_results.py::check_config`（fig67_track / fig910_assumption_profile / utilization_mode 三项，两轨 pkl 实测 OK）；三处 CLI help 文本同步；登记 `reproduction/assumptions.py::R117_RUNALL_PROTOCOL_SYNC`
- R123 数字化探针与支持模块逐行审计（2026-08-28，收尾轮）：tools/ p70 系列 18 个 + p71 系列 9 个 + p72-p86 16 个（含 p74b）+ p87-p89 3 个 + p90-p96 7 个 + p99 系列 5 个 + tools/diagnostics/ 3 个 + b4_beh_gb_diagnosis.py + _ 前缀私有脚本 14 个逐行通读（全部只读、无生产写入，p92/p95 探针模型带非生产后缀；标定系数与 R69/R71/R72/R78/P99 登记一致）；reproduction/diagnostics·grids·results·scoring·fig67_agent、tests/ 两文件、根目录 _probe_unified_literal.py 补读完成；5 处纯诊断级微小瑕疵（死代码/占位符/相对路径/冗余分支/docstring 分工不符）零结果影响不修改；非 archive 代码至此全部逐行覆盖。登记 `reproduction/assumptions.py::R123_LINE_AUDIT_DIGITIZATION_PROBES_AND_SUPPORT_MODULES`
- R122 核心模拟器与工具逐行审计（2026-08-28）：desktop_full_repro.py / fidelity_track_control.py / 3×bat / verify_results.py / r110 / r112 / r102_fair_compare / SCG 系列 / P97-101 系列逐行核对（结论无问题）；2 处轻量工具修复（零结果影响）：`tools/r110_e2e_probe.py` info 键 `success_count`→`success_5g`、`tools/r102_fair_compare.py` DO_TRAINING 分支 `run_training_curves` 参数签名修正（scenario/num_subframes/train_episodes=300/train_eval_runs=10/config_track）；R110 等价性实测 0/2400 argmax flips（max logit diff ≤1.5e-5）；5 个活观测构造点全部论文序；SCG 结构性差距登记数值按 R102 重锚口径刷新（fig6_7 static light 0.8037/0.8082、fig8 0.72）；四项遗留裁定（SCG/PoH/GB K-rep/GAE-critic）复核维持。登记 `reproduction/assumptions.py::R122_LINE_AUDIT_CORE_SIMULATORS_AND_TOOLS`
- R118 工具口径同步（2026-08-28）：`tools/fidelity_track_control.py`（判分映射 beta=peak/poisson=overall）、`tools/r66_result_diagnosis.py`（queue_occupied 键兼容）、`tools/p90_production_verify_r70.py`（config 键名修正）、`tools/r68d_fig67_agent_track.py` / `tools/diagnostics/scan_eta_flowmix.py`（docstring 口径注）；登记 `reproduction/assumptions.py::R118_TOOLING_CALIBER_SYNC`
- R68 修复前 pkl 备份：`results/backup_pre_full_sic/paper_figures_results.pkl`（partial_sic 时代，2026-08-14）
- R68c 统一字面探针：`_probe_unified_literal.py`（eta=2 + all_fail + full_sic 统一配置 vs GF 字面瀑布对照，2026-08-15）
- R69 Fig.9/10 深度对齐（2026-08-19）：论文图数字化与证据链 `tools/p70_fig10_values.py`（Fig.10 四面板数字化）、`tools/p70_latency_decomposition.py`（时延分解诊断）、`tools/p77_fig9_pixel_columns.py`（Fig.9 像素级全列扫描）、`tools/p78_curve_swap_verify.py`（互换假设验证，后被 P83-P86 证伪）、`tools/p83_fig9_dash_patterns.py` + `tools/p84_fig9_all_objects.py`（矢量虚线模式）、`tools/p86_fig9_legend_hires.py`（图例高清裁剪+浏览器目视）；最终闭环验证 `tools/p87_final_alignment.py` + `logs/p87_final_alignment.json`；Fig.10(c) 恒100%残留的结构性探针 `tools/p88_fig10c_tail_probe.py` + `logs/p88_fig10c_tail_probe.json`（stratified_with_tail 候选仅移至 99.65-99.87 近平线，证实需未公开 aos 尾部分布才能复现论文 98.3→97.6 缓降，不采纳）；假设登记 `reproduction/assumptions.py::R69_FIG910_LATENCY_AND_LABELS`
- R70 CL AoS 尾部标定与采纳（2026-08-21）：解析标定探针 `tools/p89_fig10c_tail_calibration.py` + `logs/p89_fig10c_tail_calibration.json`（c0/c1/c2/c3 四配置全面板对照，预注册判据 C1-C3）；假设登记 `reproduction/assumptions.py::R70_CL_AOS_TAIL_CALIBRATED`；生产变更 = `reproduction/fig910.py`（stratified_with_tail 重写为两带标定版、fig910_aos_tail 成为默认 profile）
- R69/R70 提交与 carry-forward 核验（2026-08-21，commit `b5def8f`）：`tools/p91_carryforward_verify.py` + `logs/p91_carryforward_verify.json`——生产 pkl（R70 重跑，仅 Fig.9/10）vs `results/backup_pre_r69_latency/`：fig5/fig6_7/fig8 value_diffs=0、fig11_12 value_diffs=0（仅 agent 对象引用）、fig9_10 预期差异 ⇒ R69/R70 对其余图零影响（§8-3 建议的全量 stage1 复核以此逐位对比替代）
- R71 Table III 参数回收（2026-08-22）：证据文件 `Table_III_参数表.md` / `Table_III_参数表.json`（仓库根目录，论文 Table III 图像的忠实转写，paper.md 文本提取时表体丢失，用户确认可靠性）；假设登记 `reproduction/assumptions.py::R71_TABLE_III_PARAMS_RECOVERED`；RL 超参 A/B 探针 `tools/p92_rl_hyperparam_ab.py` + `logs/p92_rl_hyperparam_ab.json`
- R71 采纳与 R72 预重训审计（2026-08-22）：采纳提交 `a864640`（PPOConfig 默认切 Table III 值）；重跑前备份 `results/backup_pre_r71_rl_hyperparams/` + `models/backup_pre_r71_rl_hyperparams/`（8 个生产模型）；采纳流水线 `run_r71_adoption.bat`（stage1-6，日志 logs/r71_*）；核验 `tools/p93_r71_adoption_verify.py`；预重训审计 `reproduction/assumptions.py::R72_PRE_RETRAIN_AUDIT` + Fig.5 数字化 `tools/p94_fig5_arrival_calibration.py` + `logs/p94_fig5_arrival_calibration.json`（含 p75/p79/p80 误抓 Fig.6 的溯源更正，裁剪图 logs/p94_fig5_*.png）
- R73 记忆卫生（2026-08-22）：负向记忆登记表 `docs/memory_hygiene.md`（10 条已推翻结论+现行结论对照，判断前必查）；外部 IDE 记忆文件加 SUPERSEDED 横幅；7 个历史 bat → `archive/scripts/`、8-06 评估报告 → `archive/docs/`（本文件 §5/§7 引用已同步）；README 权威指引重写；models/ 探针模型 → `models/archive_probes/`；登记 `reproduction/assumptions.py::R73_MEMORY_HYGIENE`
- R74 双轨全面排查（2026-08-22）：公式覆盖检查完成（Eq.1-30 全部有实现+登记链，流量混合顺序验证 CL=0.6 为主流量与 L2061-2063 一致）；两项新发现登记 `assumptions.py::R74_TWO_TRACK_SWEEP`——(a) 论文 VI-B 承诺的 coverage 实验 正文从未出现（论文侧悬空，零复现影响）；(b) **adaptive-lr 方法层张力**：论文 L2332-2338 明确把 CMA-PPO 收敛优势归因于每次迭代调 lr，忠实轨因 P2a 阈值失配而禁用——R74a 候选（per-step 尺度重校准后重新启用），排队于 R71 采纳重训之后
- R75 绝对量级验证（2026-08-22）：`tools/p96_fig67_absolute_validation.py` + `logs/p96_fig67_absolute_validation.json`（论文锚点来自 logs/p96_fig6a/b_hires.png 500dpi 渲染 + 正文引文互证）；登记 `assumptions.py::R75_ABSOLUTE_VALIDATION`（含 mini-slot 零使用说明、Algorithm 1/2/4 抽查、Fig.6(b) 正文引文对 BeH 目标的再确认）；P95 探针 `tools/p95_adaptive_lr_windowed.py` + `logs/p95_adaptive_lr_windowed.json`（R74a 不采纳 + torch 播种纪律）
- R71 采纳全流水线完成与核验（2026-08-23）：校准轨 `tools/p93_r71_adoption_verify.py` + `logs/p93_r71_adoption_verify.json`（OVERALL PASS，heavy_beta 违规修复）；忠实轨 `logs/p93b_fidelity_verify.json`（OVERALL PASS）；登记 `assumptions.py::R71_ADOPTION_FINAL`；P97/P98 工作点探针链（P97A/P97B/P97c/P98）与采纳决策门见 `P97C_SCREENING_RESULT`（三选项待用户）
- R76 载频假设采纳（2026-08-24）：fc=2.5GHz（NR n41）；证据链 `tools/p96_fig67_absolute_validation.py` → `p97_sinr_decomposition.py` → `p97b/p97c` → `p98` → `p97d_operating_point_10run_confirm.py`（ADOPT=true 五判据）；重跑日志 `logs/r76_fig678_rerun.log`、`logs/r76_fidelity_rerun.log`；重跑前备份 `results/backup_pre_r76_fc2p5/`；登记 `assumptions.py::R76_FC_N41_ADOPTION`；随访项：两轨 fig11_12 in-run 重跑、智能体在新物理下重训（可选）
- R78 r76b 重训闭环 + P99 数字化裁决（2026-08-26）：重训编排 `run_r76b_retrain.bat`（stage3→5；日志 `logs/r76b_calibration_retrain.log`、`r76b_fig8_rerun.log`、`r76b_fig1112_rerun.log`、`r76b_fidelity_retrain.log`、`r76b_fidelity_rerun.log`；重训前权重备份 `models/backup_pre_r76b_retrain/`，生产 pkl 已含 r76b 智能体评估结果）；Fig.8/Fig.11-12 数字化 `tools/p99_fig8_digitize_main.py`、`tools/p99_fig1112_digitize.py`、`tools/p99_fig1112_series.py`（辅以 `tools/_p99_*.py` 探索脚本）+ 证据 `logs/p99_fig8_paper_vs_repro.json`、`logs/p99_fig1112_series.json`、`logs/p99_fig1112_raw.json`；裁决登记 `assumptions.py::R78_R76B_RETRAIN_P99_ADJUDICATION`——GB 机制实现经 light 侧吻合（10.88 vs 论文 10.33%）证实正确，heavy GB 效应偏低归因论文未公开 MCG/SCG 基线物理（复现 MCG 绝对值高 33-46%）；Fig.11/12 图例 OCR 证实论文 DDQN 跑 MCG-GF-NOMA 无 GB 框架（复现 D10 fix 一致，无需重训）；PPO/DDQN 平台比差异登记为已知；R76 随访项（3.5GHz 训练智能体注意事项、fig11_12 in-run 重跑）全部关闭
- R100/R101 旋钮消融与全撤（2026-08-26）：消融 `tools/p100_calibration_knob_ablation.py` + `logs/p100_calibration_knob_ablation.json`（窗口口径诊断 `tools/_p100b_window_diagnostic.py`）；P101 预注册判据 `tools/p101_adjudicate.py`（判据锁定提交 87e8008）+ 裁定 `logs/p101_adjudication.json`；重训/重跑日志 `logs/p101_light_retrain.log`、`logs/p101_fig678_rerun.log`、`logs/p101_fig1112_rerun.log`、`logs/p101_fig8_fixed_rerun.log`；G4b 法证链 `tools/p101b_fig8_stream_forensics.py` + `logs/p101b_fig8_stream_forensics.json`（R78 四值逐位复现）与 `tools/p101c_fig8_fixed_harness_invariance.py` + `logs/p101c_fig8_fixed_harness_invariance.json`（heavy 不变性正向证明）；撤销前 light 模型备份 `models/backup_pre_p101/`；登记 `assumptions.py::R100_P100_CALIBRATION_KNOB_ABLATION` / `R101_P101_FULL_KNOB_REMOVAL_ADOPTED`
- R101 后续 fig5/9/10 重跑（2026-08-27）：日志 `logs/r101_fig5910_rerun.log`（figures 5,9-10）与 `logs/r101_fig910_canonical_rerun.log`（figures 9-10 典范前缀）；校验 `tools/_r101_fig5910_verify.py` + `logs/r101_fig5910_verify.json`（PASS：fig9_10 与 R70 登记值逐位一致、其余图零差）；重跑前备份 `results/backup_pre_r101_fig5910/`。**复现约束（图段级流耦合，P101 教训的同型延伸，已被 R102 取代）**：`generate_paper_figures_v2` 仿真阶段仅开头 `seed_all` 一次，图段共享进程 np.random 流——fig5 先跑会使 fig9/10 偏离登记值（首轮 917 处 ~0.2µs 级差异即此伪影）；R102 前复现 fig9/10 登记值须用 `--figures 9-10` 单独进程
- R102 图段级 RNG 隔离（2026-08-27）：`generate_paper_figures_v2.build_result_package` 六个图段块（fig5/6/7/8/9_10/11_12 循环内逐图）入口各 `seed_all(seed)`——图段值只依赖图段自身，与进程内其他图段组合无关（彻底消除 P101-G4b 场景段耦合 / R101 fig910 前缀移位这类伪影类）。预登记 C1-C4 全 PASS（提交 24db83f 锁定于改码前；`assumptions.py::R102_SECTION_LEVEL_RNG_ISOLATION`）：C1 五个 carry 段（fig5 / fig6_7.beta / fig8 / fig9_10 / fig11_12.light）与备份逐位零差；C2 fig7 重锚 PoL 7.19（+0.32pp，带内）/ PoH 47.29（+0.82pp，门内，漂移在改码前经 fresh-seed 探针实测）；C3 fig12 heavy 新实现上升+平台双门过（beta 18324→18874、poisson 24813→24936，last10 漂移 −0.9%/−1.1% 实现级）；C4 组合不变性（混合 `--figures 6,7` 进程逐位复现 fig6 登记值 + fig7 新锚定值）。证据 `tools/_r102_fig7_drift.py`、`_r102_verify.py`、`_r102_c4_verify.py` + `logs/r102_fig7_probe.log`、`r102_fig7_prod_rerun.log`、`r102_c4_mixed_67.log`、`r102_fig12_rerun.log`、`r102_verification.json`、`r102_c4_verify.json`；改前备份 `results/backup_pre_r102_section_reseed/`。**R102 起任意 `--figures` 组合均可复现各段登记值**
- R103 双轨差异回答（2026-08-27，用户追问）：当前两轨**唯一差异 = RL 训练方法**，物理配置逐位统一；公平对等比较（`tools/r102_fair_compare.py` + `logs/r102_fair_compare.json` + pkl `results/r102_fair_compare.pkl`，R102 流隔离、1000sf×10runs、seed 42）：Fig.6/7 static 16 个数组全逐位相等，8 项度量差值 0.00pp——物理归一零差正向证明；剩余差距全在 agent 层：Fig.8 gb_eff 校准领先忠实 LB/LP/HB/HP = +2.04/+1.24/+1.68/−0.19pp（平均 +1.19pp）；Fig.11/12 heavy plateau +780/episode（≈+3-4%）；动力学定性两轨均上升收敛（差距是 plateau 高度，不是形状失败）。登记 `assumptions.py::R103_DUAL_TRACK_RL_ONLY_DIFFERENCE`。
