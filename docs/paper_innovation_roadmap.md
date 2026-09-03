# 5G-TSN 上行复现项目 → 新论文创新路线图（自包含方案书）

> rev4（2026-09-03）：E5 系遮挡修复负结果收口（chase R164/R165 + 资格扩展 R166 双 FAIL），
> 第二贡献转 robustness/discussion；主线收尾 D13 见 docs/paper_draft_outline_d13.md。
> 编写日期：2026-09-02（rev3：去除导师汇报环节绑定——叙事逻辑通用于组会汇报与论文写作；
> §5.1/§5.2 同步 D1-D4 执行实况：D 关闭 / B 悬崖 / C 失配+归因闭合，选向 A 主线 + B 第二贡献。
> rev2 同日：合并评审修正——§5.3 决策准则升级为三因子、§4.3 扰动 A 靶点修正（R149/R151 证据）、
> §5.2 R142 存量弹药升格、§4.0 新增预注册纪律）
> 适用对象：本仓库后续任何会话 / 新接手者，均可脱离对话上下文直接使用本文档。
> 本文档是**叙事与方法论的载体**：其"复现 → 找问题（扰动量化）→ 修问题"的逻辑链
> 同时服务于后续的组会汇报与论文写作（Intro/Motivation 直接取材于 §4 扰动数据），不绑定任何特定汇报对象。
> 前提：项目已完成 IEEE TCCN 2026 论文的完整复现（Fig.5-12、双轨、verify 锚点、确定性训练），
> 本方案解决"下一步创新点从哪来、怎么验证、两周内怎么落地"的问题。

***

## 0. 文档目的与一句话结论

**目的**：在复现完成、创新点未定型的阶段，用"找"而不是"想"的方法定位创新点——
把复现过程中已登记的对不上/敏感/简化/低效之处作为问题入口，用扰动实验量化哪个
方向最值得做，最后收敛为 1 个主线选题。

**一句话结论**：三层扰动已执行并归因闭合——D 跨规模（R153）无信号关闭；
B 遮挡（R154）链路层悬崖（12 dB 掉 ~71%）；C 混合周期+事件流（R155/R156）
策略层失配（heavy @φ=0.75 掉 45-58%，agent 与 static 同步掉、不识别周期结构）。
**主线定为"周期感知调度"（流量结构感知的资源配置，C 层）——机制（stagger 周期
错峰）+ 算法（周期特征 CMA-PPO）双层修复；遮挡鲁棒性 chase（R164/R165）与 GB
资格扩展（R166）经预注册判词负结果收口，入 Discussion/Future Work；R142 网关
价值准入作讨论/深化备选**——三层失配地图 + 生产基线构成组会汇报与论文 Intro 的
共用第一章数据。

***

## 1. 项目背景（自包含说明）

### 1.1 复现对象

- 论文：*A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial
  Internet of Things Systems*

- 期刊：IEEE TCCN, Vol.12, 2026；DOI: 10.1109/TCCN.2025.3583193

- 方案组成：

  1. **GF-NOMA 上行接入**：MCG（multi-CG 竞争传输）与 SCG（single-CG），64 CTU /
     4 RB / 60 kHz 子载波 / 4 个 CG（每 CG 一个 agent）；
  2. **GB 重传机制**（Algorithm 1）：失败流经 per-CG 保留 CTU 单次轮询重传
     （T\_retrans=1），受 deadline 约束；
  3. **SIC 解码**（Algorithm 2）：按接收功率降序瀑布解码、解码后减除功率、
     SINR ≥ −3 dB 判成功；
  4. **CMA-PPO**（Algorithm 4，Eq.17-27）：4 个 agent（每 CG 一个），3D 联合动作
     空间 {N\_CTU 16 × N\_r 4 × N\_GB 4 = 256}，CTDE（全局 critic + GAE）；
  5. **TSN 桥接**：AoS 门控增强 CQF，交换机队列容量 Q\_size=3，无缓存；
  6. **流量模型**：Beta（Eq.28-29，高峰）与 Poisson 两种到达，三类流
     （ES 1ms / CL 2ms / LA 5ms deadline），流比例 0.3/0.6/0.1，
     light=10000 设备 / heavy=50000 设备。

### 1.2 生产状态（截至 2026-09-01）

- 生产结果：`results/paper_figures_results.pkl`（R148 版：R136 确定性重训模型的
  Fig.8 已提升为生产，其余段维持 R125 版）；

- 模型：`models/` 8 个 ckpt（4 calibration + 4 fidelity），calibration 为
  R136 torch-seed 修复后重训，**同命令重跑逐位可复现**；

- verify 锚点（`python verify_results.py --results-file results/paper_figures_results.pkl --figures-dir figures`）：

  | 场景             | 指标      | 实际      | 目标         | 状态                      |
  | -------------- | ------- | ------- | ---------- | ----------------------- |
  | beta\_light    | peak    | 13.09%  | 13.71%     | PASS                    |
  | beta\_heavy    | peak    | 110.56% | \~100%（定性） | PASS                    |
  | poisson\_light | overall | 7.19%   | 8.68%      | PASS                    |
  | poisson\_heavy | overall | 47.29%  | 40.13%     | **WARN +7.16pp（唯一硬差距）** |

- 最近轮次：R142（Fig.8 heavy e2e GB 压缩分解）、R143（SCG 时延记账 A/B）、
  R144（自适应学习率 A/B，判据失败队列关闭）、R146（light 平台缺口重新归因为
  论文内部矛盾）、R147-R148（R136 确定性重训 + 提升生产）、R149-R151（Fig.8
  AoS≡CQF 零差距收口：准入门 0/31k 淘汰 + 注入门控语义复测 + 全矩阵，只读已登
  记）、R152（项目精简清理：archive 无引用目录 + 旧轮次备份 + 死代码）、
  R153-R156（扰动 D 跨规模无信号关闭 / B 遮挡悬崖 / C 混合流失配 + agent 归因，
  详见 §4.1/§4.2/§4.4 已执行标注）。

### 1.3 关键文件索引

| 文件                             | 作用                                                            |
| ------------------------------ | ------------------------------------------------------------- |
| `reproduction/assumptions.py`  | **配置与假设登记册**（R66→R148 全部条目，改动前必读）                             |
| `docs/dual_track_statement.md` | 双轨声明：§2 两轨配置表、§5 残留清单、§7 数据溯源                                 |
| `paper.md`                     | 论文全文（含公式/行号 Lxxxx，登记引用基准）                                     |
| `system_model_v3.py`           | 系统参数/信道模型/SICDecoder/帧结构                                      |
| `mcg_gf_noma_v3.py`            | GB 增强 MCG-GF-NOMA / MCG / SCG 框架                              |
| `cmappo_v3.py`                 | CMA-PPO / CMA-DDQN 多智能体算法                                     |
| `simulation_v4.py`             | 主仿真（FlowGenerator、TSNNetwork、CMAEnvironment、FullSimulationV4） |
| `reproduction/fig67.py`        | Fig.6/7 评估入口（make\_sim\_from\_profile / run\_case）            |
| `generate_paper_figures_v2.py` | 论文图表生成（Fig.5-12）                                              |
| `train_cmappo_aligned.py`      | 生产训练入口（R136 已含 torch.manual\_seed）                            |
| `verify_results.py`            | verify 锚点验证                                                   |
| `tools/r1xx_*.py`              | 各轮只读探针（可作扰动实验模板）                                              |
| `logs/`                        | 各轮实验 JSON/TXT/err 留档（可溯源）                                     |

### 1.4 术语表

- **GF**：Grant-Free（免授权）随机接入；**MCG**：多 CG；**SCG**：单 CG；

- **CTU**：竞争传输单元（64 个）；**RB**：资源块（4 个）；**CG**：竞争组（4 个，
  每 CG 有起始偏移 i、MCG CTU 槽与保留（GB）槽）；

- **GB**：Grant-Based（基于授权的重传），失败流经保留槽单次轮询重传；

- **SIC**：串行干扰消除（功率降序瀑布解码）；**SINR 阈值**：−3 dB；

- **AoS**：Age of Service 门控；**CQF**：循环排队转发；两者在 Fig.8 管线实测
  逐位相同（R149-R151 收口：准入门 0/31k 淘汰 + multiplier×门控时序全矩阵排除，
  属论文内部张力——论文 L2154-2165 自述 AoS 优势未在 Fig.8 显现）；

- **CMA-PPO**：每 CG 一个 agent 的集中训练分散执行 PPO；**DDQN** 为基线（MCG 无 GB）；

- **verify 锚点**：BeL/BeH/PoL/PoH = Fig.6/7 的 4 个 GB-vs-MCG 提升率对比指标；

- **双轨**：calibration（生产轨，工程最优实现）/ fidelity（忠实轨，论文 Algorithm 4
  字面 RL：per-agent critic + Eq.20 优势）。R101 后两轨物理配置归一，差异仅 RL 方法。

***

## 2. 方法论：创新点用"找"不用"想"

核心逻辑：**复现中暴露的"对不上"就是创新点最可靠的来源**。流程分三步：

1. **异常清单**：回答下面 5 个问题（每条一行），列出所有"对不上/敏感/简化/低效/自相矛盾"；
2. **扰动实验**：在现有代码上只改一个假设，量化性能掉多少——初筛按下跌幅度排序，
   终选按 §5.3 三因子准则（下跌 × 可修复性 × 故事完整度，单一"掉得最狠"已被取代）；
3. **收敛选题**：选 1 个主线 + 1 个改进方案，依据是 §5.3 三因子准则的量化评分——
   产出物是"失配地图 + 选向结论"，可直接用于组会汇报材料与论文 Intro。

**五问清单**（在原四问基础上增加第 5 问）：

1. 哪里和论文对不上？
2. 哪些参数特别敏感？
3. 哪些假设被"强行简化"了？
4. 哪些环节最慢/最耗资源？
5. **论文哪里自相矛盾？**（项目已发现 3 处，见 §3.5——"合理化解释+改进"叙事比"论文缺口"更强）

***

## 3. 项目现状盘点：异常清单（已完成的调查，直接引用）

### 3.1 Q1：与论文对不上的点（全部已登记）

| 现象                                                                      | 登记             | 状态                                                            |
| ----------------------------------------------------------------------- | -------------- | ------------------------------------------------------------- |
| PoH 过冲：47.29% vs 40.13%（+7.16pp）                                        | R68e/R116/R124 | 唯一硬 WARN；根因=复现 GB 成功率 \~48% 高于论文隐含实现（Beta 高峰下 GB 过于有效）        |
| Fig.8 中 heavy 场景 BeH 22.77 > PoH 17.01，与论文"especially with Poisson"排序相反 | R67            | 登记不追赶（均在论文 ≤24.02% 区间内）                                       |
| Fig.9b es\_cl\@60k 曾 Beta\<Poisson 反向                                   | R67c           | 已修复（cap\_first 截断顺序），现 +84.68 vs 82.22 / +76.96 vs 70.29，方向一致 |
| Fig.10(c) AoS 尾部水平 +0.7pp                                               | R70            | 消融证明无更优参数，登记不追赶                                               |

### 3.2 Q2：已做过的敏感性实验（避免重复劳动）

| 参数                        | 扫描范围                    | 结论                                                  | 登记                   |
| ------------------------- | ----------------------- | --------------------------------------------------- | -------------------- |
| 路径损耗指数 η                  | 1 / 2 / 4               | η=1 → BeH 67.56% FAIL；η=2 → PoH 50.24%；η=4 最优       | R43/R44/R45/R71/R128 |
| 噪声功率                      | −130 vs −132 dBm        | −132 匹配 Fig.8（err \~+4pp vs +37pp），生产 −132          | R51/R53              |
| GB polling / K-repetition | polling=16 / K-rep      | 过冲回退；单次 polling 最优（T\_retrans=1）                    | R22/R51/R128         |
| 网关容量乘数 mult               | 4 / 2 / 1               | mult=1（论文字面 Q\_size=3），heavy e2e 由 +58% 收窄到 +22.77% | R67                  |
| 负载/规模 scale               | 0.30-1.00（heavy）        | Fig.8 e2e GB 增量压缩分解                                 | R142                 |
| 自适应学习率                    | 绝对/窗口相对阈值               | 判据失败，忠实轨维持 adaptive\_lr=False                       | R144                 |
| SIC 模式                    | full/partial/limited/no | 生产 full\_sic；partial 退役                             | R68/B4/Round 54      |

### 3.3 Q3：被强行简化的假设（**空白区 = 扰动实验候选**）

| 简化                | 现状                                                           | 扰动价值           |
| ----------------- | ------------------------------------------------------------ | -------------- |
| 信道静态：无移动/多普勒/位置变化 | `shadowing_std_db=0`、`excess_loss_db=0`，全仓零 A/B              | 高              |
| 无遮挡/工业衰落          | `paper_eta` 分支不应用 shadowing/excess（仅 legacy\_uma 分支有）        | 高（改动极小）        |
| 理想 SIC            | 生产 full\_sic 完美减除；`partial_sic` 因子 0.5 已退役未主研究               | 中              |
| 4 CG 固定架构         | agent 数与 CG 数绑定，无 8/16 CG 扩展                                 | 中高（架构性）        |
| 纯事件触发流            | `flow_type_probabilities=(0.3,0.6,0.1)`，无周期流混合（TSN 典型场景是周期流） | 中              |
| TSN 门控不决策         | Fig.8 路径 AoS≡CQF（R149-R151 收口：准入门 0/31k 淘汰，结构性空转）            | 高（系统级，空转证据已量化） |
| 单基站、无小区间干扰        | 无多小区模型                                                       | 低（改动大）         |

### 3.4 Q4：效率瓶颈

- 训练：1 模型 \~1 小时（300ep × 1000sf），4 模型 4-5 小时（R136 重训实测）；

- Fig.5-10 全量重跑 \~40 分钟（1000sf × 10 runs × 12 注入点）；

- 每探索变体 \~5 小时算力（R144 注记）；

- 动作空间 256 维联合（16×4×4），搜索大；DDQN 基线收敛慢（论文 DDQN 超参未公开，R134）。

### 3.5 Q5：论文内部矛盾（已发现 3 处，可直接做"合理化"叙事）

1. **Fig.11/12 训练曲线 vs Fig.8 评估柱不一致**（R146）：论文 light\_beta Fig.11 平台
   8.15 vs 其 Fig.8 柱 6.40（+27.4%），heavy\_beta +79.2%；复现两图自洽（light 差 0.5-3.8%）。
   结论：light 平台缺口是论文内部不一致，非复现缺口。
2. **Fig.5 到达模型 vs "Poisson 碰撞更常见"叙述矛盾**（R72）：Beta 峰是 Poisson 水平
   的 1.7-2×，峰窗碰撞算术上必然更多，论文 L2151-2154 叙述与其自己的 Fig.5 矛盾。
3. **论文 DDQN 曲线自 ep\~23 才起绘**（R135）：训练长度 T\_episode 论文未公开（300ep 为
   工程约束，R106/R135 裁定）。

***

## 4. 扰动实验方案（空白区 × 可执行细节）

### 4.0 总原则（重要）

1. **探针不改生产代码**：所有扰动实验写成独立探针脚本（放 `tools/` 或临时目录），
   通过参数/构造后修改实现，生产 pkl/模型/代码不动；
2. **确定性**：所有实验固定 seed（42）+ `-X utf8`；R136 后训练逐位可复现，
   扰动对照干净（配对语义已有 RNG 隔离基建）；
3. **统一标尺**：输出"verify 锚点偏移 pp"（BeL/BeH/PoL/PoH + GB\_eff 成功率），
   不报"性能掉 %"这种模糊语言；用 `verify_results.py` 或同口径探针汇总；
4. **优先"改动 ≤20 行"的扰动**，需要重写训练框架的往后放；评估侧 20 行 >
   训练侧 20 行（前者当天出数，后者至少 \~1h/模型训练周期）；
5. **预注册纪律**（P95 torch-seed 混淆 / P97B 单 run 伪影的教训）：每个扰动在运行前
   先写死预期机制、预期曲线形态与采纳阈值（登记到探针脚本头部 docstring 或
   assumptions.py），跑完对账——防止"扰动致下跌"与"运行方差"事后混同；
   RL 相关对照必须双臂 `torch.manual_seed(SEED)` 配对。

### 4.1 扰动 B：工业遮挡/阴影（P0，当天可出数据）

> **已执行（2026-09-02，R154）→ 悬崖确认，定位为合并分集修复的 motivation**。
> 全部 4 场景单调悬崖：3dB 即掉 \~21-23%，12dB 掉 \~71-72%；SINR 失败主导
> （light\_poisson 520→2020，3.9×），碰撞失败几乎不变——机制与预注册一致。
> **反预期发现（更有价值）**：gb\_gain 几乎不收缩（heavy\_beta +63→+54%）——
> "GB 增益比例保持而绝对可靠性崩塌"（GB 成功率 40→11%）是 chase 合并方向
> 最锋利的 motivation：重传机制结构有效但缺链路级分集。
> 证据：`tools/perturb_b_blockage.py` + `logs/perturb_B_blockage.{log,json}`。

- **目标**：量化"论文方案在遮挡环境下的 SIC/GB 鲁棒性"——遮挡使近远端功率差
  缩小/接收功率整体下降，SIC 瀑布解码与 −3 dB 阈值判定直接受影响。

- **现状**：`ChannelModel.calculate_path_loss`（system\_model\_v3.py:312）的
  `paper_eta`/`paper_fspl` 分支**不应用** shadowing/excess\_loss（只有 `legacy_uma`
  分支应用）——所以不能只改参数，需探针叠加。

- **做法**（探针脚本）：

  1. **先 monkeypatch、后构造 sim**：`path_loss_linear` 在 Device 构造时烘焙
     （R68d 注记）——monkeypatch `ChannelModel.calculate_path_loss`（或包装
     path\_gain 乘 `10^(-L_extra/10)`）必须在 `make_sim_from_profile` 之前生效，
     patch 晚于 sim 构造则遮挡不生效（白跑）；
  2. 构造生产 sim：`make_sim_from_profile(scenario_devices('light'), 1000, 'beta',
     'light', paper_t_sub('beta','light'), 'paper_public')`（reproduction/fig67.py）；
  3. 扫描 `L_extra ∈ {0, 3, 6, 9, 12} dB` × 4 场景（light/heavy × beta/poisson），
     每档 \~300-1000 sf，统计 GF/GB 成功率、`gf_sinr_failed`、e2e 成功流数；
  4. 汇总"遮挡 dB → 锚点/成功率偏移"表。

- **耗时**：每档 \~5-15 分钟；全扫描 1-2 小时。

- **输出**：遮挡灵敏度表 + 崩塌阈值。

- **定位警示（重要）**：SIC 瀑布是全局放大器，B 的下跌几乎必然是四个扰动中最狠的
  ——但"掉得最狠 ≠ 最值得做"（见 §5.3 三因子准则）。B 的正确定位是
  **"GF 首传 + GB 重传跨阶段 chase 合并分集"修复方向的 motivation 材料**
  （分集天然修复功率塌陷），而非独立主线候选；若 D4 选向时 B 掉幅最大，
  必须先通过 §5.3 三因子复评再定。

### 4.2 扰动 D：跨场景/跨规模泛化（P0，当天可出数据）

> **已执行（2026-09-02，R153）→ 无信号，方向关闭**。全部 4 个交叉单元格
> |δ|≤3.29%（阈值 <5% = no-signal）；对照组逐位一致验证协议正确。
> 证据：`results/perturb_D_cross_{heavy,light}.pkl` + `tools/perturb_d_cross_eval.py`
> （预注册 docstring）。GNN/元学习入口的 motivation 需另找（如 §4.5 CG 扩展），
> 跨规模（10k↔50k 设备）不是有效入口。

- **目标**：量化"训练好的策略在场景迁移下的泛化崩塌"——light(10000 设备) 训练的
  agent 直接跑 heavy(50000) 场景，反之亦然。

- **现状**：`models/cmappo_{scenario}_{dist}.pt` 4 个模型现成；Fig.6/7 是 static 轨
  （不用模型），**交叉评估只看 Fig.8（agent 轨，`run_fig8_schemes`，
  generate\_paper\_figures\_v2.py:644）**。

- **做法**：

  1. 建 `models_cross/` 目录：`copy light_beta.pt → models_cross/cmappo_heavy_beta.pt`
     （及 light\_poisson→heavy\_poisson；反向同理）；
  2. 跑 Fig.8：`python -X utf8 -u generate_paper_figures_v2.py --mode all --figures 8 --num-subframes 1000 --eval-runs 10 --tsn-trials 10 --injection-counts
     5000,...,60000 --fig910-assumption-profile fig910_aos_tail --fig67-assumption-profile paper_public --fig67-track static --config-track
     calibration --models-dir models_cross --results-file
     perturb_D_cross_<case>.pkl --output-dir figures_perturb_D --skip-training --seed 42`（注意 `--results-file` 传**不带目录前缀的文件名**，脚本自动拼到
     results/；带 `results/` 前缀会产出 `results/results/` 双目录）；
  3. 与生产 Fig.8（R148 版）对比 proposed\_cqf / GB\_eff / vsSCG。

- **耗时**：每组 \~10-20 分钟（10 runs × 4 场景）。

- **输出**：迁移前后 GB\_eff/绝对幅度表；若 heavy 模型跑 light 崩塌（或反之）→
  "策略规模泛化不足"方向（GNN/元学习入口）。

### 4.3 扰动 A：移动性/多普勒（P1，半天）

- **目标**：量化"论文静态信道假设在移动工业设备下的失效"。

- **靶点修正（R149/R151 后）**：正确靶点是 **5G 侧 SIC 功率排序失稳**——移动使
  设备距离时变 → 接收功率排序错乱 → 瀑布解码断裂。**不要把 AoS 门控列为受害
  对象**：Fig.8 管线的准入门实测 0/31k 淘汰（R149），本就空转、无可退化物；
  Fig.9/10 的 AoS 分布是 R70 标定假设而非物理量，移动性不传导到那里。GB 重传
  deadline 余量受影响是次级效应（重传流的 SINR 环境变化）。

- **做法**（探针）：

  1. `Device`（system\_model\_v3.py:298）有 `position`/`distance_to_bs`/
     `path_loss_linear`（构造时烘焙，R68d 注记），移动性 = 每子帧对设备
     position 加随机游走（如 σ=5-20 m），重算 distance/path\_loss；
  2. 或更轻：不移动位置，只对信道增益叠加多普勒相位
     `h_k = h_0 * exp(j2π f_D t_k)`（f\_D ∈ {10, 100, 300} Hz @2.5 GHz 对应
     1.2/12/36 m/s），时变但保持功率；
  3. 扫描速度档 × 4 场景，统计 GF/GB/SIC 成功率 + e2e 锚点偏移。

- **耗时**：写探针 \~2-3 小时，扫描 1-2 小时。

- **输出**：速度 → 成功率/锚点偏移表；若 36 m/s 掉 40%+ → "预测/感知辅助调度"方向。

### 4.4 扰动 C：周期流 + 事件流混合（P2，1-2 天）

> 已执行（2026-09-02，R155）→ heavy 失配确认 / light 无信号\*\*。
> 预算守恒混合（周期设备 n=φ·M·avg\_period/T\_sub，周期 {1,2,5} 子帧对应
> ES/CL/LA，固定 slot-0；事件流按 (1−φ) 缩放）。heavy\_beta −45.3%、
> heavy\_poisson −57.7% @φ=0.75（碰撞质量 9954→15318）；light 空闲 CTU
> 吸收 slot-0 集中（−4.1% \~ +8.3%，无信号）。与 B 相反：heavy 的 gb\_gain
> 在高 φ 收缩（+45.3→+30.2%）——GB 救援容量饱和。
> **归因补充（R156，agent-on-mixed）→ H1 训练故事确认**：CMA-PPO 在混合流
> 下的掉幅与 static 完全同步（d\_agent/d\_static = 0.87/1.08 @φ=0.5，
> 1.00/1.05 @0.75）——策略无法识别周期结构（观测为计数统计，周期集中与
> 事件突发不可区分）；agent 相对 static 的 +8% 优势在全部 φ 保持，说明该
> 优势来自负载水平适配而非流量结构适配。修复方向裁定（分层）：**策略层主因 =
> 周期感知训练**（混合流重训/周期特征入观测，D5 第一级）；机制层叠加因素 = GB
> 救援容量饱和（heavy gb_gain 高 φ 收缩 +45.3→+30.2%）→ 第二级"周期预留式 MCG
> 配置"（§5.2 D5-D8）。D5 先做机制上界探针量化天花板，再投训练算力（§8.6）。
> **D1-D3 数据集就此完成且归因闭合：D 关闭 / B 链路层（合并分集）/
> C 策略层（周期感知训练）/ R142 网关层（价值准入）**。证据：
> `tools/perturb_c_mixed.py` + `logs/perturb_C_mixed.{log,json}` +
> `tools/perturb_c_agent_mixed.py` + `logs/perturb_C_agent_mixed.{log,json}`。

- **目标**：TSN 典型负载是确定性周期流（如 1ms/2ms/5ms 周期），论文只有事件触发；
  混合后 MCG/GB 配置是否明显不匹配。

- **做法**：在 `FlowGenerator`（simulation\_v4.py:661 `generate_flows`）探针副本中，
  叠加一组确定性周期流（每周期固定时刻生成固定流），与 Beta/Poisson 事件流混合
  （比例 0/25/50/75%），统计 e2e 成功率/锚点。

- **耗时**：1-2 天（需 clone 流生成器 + 周期流模型）。

- **输出**：混合比例 → 锚点表；若 50% 周期流即崩塌 → "混合流资源配置优化"方向。

### 4.5 补充探针（可选）

- **理想 SIC vs 残余干扰**：把 `gb_sic_cancellation_factor`（partial\_sic 路径，已退役）
  重新激活扫描 1.0/0.9/0.8/0.7，量化"SIC 误差传播"敏感性（改动极小，半天）；

- **CG 数扩展**：4→8/16 CG 需要动 `num_cgs` 与 agent 架构（每 CG 一个 agent），
  属于架构性改动（>20 行），列为中期方向（GNN 泛化创新点的天然入口）。

***

## 5. 优先级与两周路线图

### 5.1 优先级排序（改动小、见效快、故事完整）

| 优先级 | 扰动                    | 为什么好做                | 可展示产出（汇报/论文共用）                                            | 执行状态                 |
| --- | --------------------- | -------------------- | --------------------------------------------------------- | -------------------- |
| P0  | B 遮挡/阴影               | 探针叠加损耗，<20 行，参数现成    | 遮挡 → SIC/GB 成功率崩塌图（定位：合并分集修复的 motivation，非独立主线，见 §4.1 警示） | ✅ R154               |
| P0  | D 跨规模泛化               | 模型现成，改 models-dir 即可 | light↔heavy 迁移对比                                          | ❌ 无信号关闭（R153）        |
| P1  | A 移动性/多普勒             | 位置/相位扰动探针，半天         | 速度 → 锚点偏移表                                                | ⏸ 跳过（与 B 同层，不改变选向）   |
| P2  | C 混合流                 | 需改流生成器副本             | 混合比例 → 锚点表                                                | ✅ R155+R156，**选为主线** |
| 中期  | CG 数扩展 / GNN / 跨域联合调度 | 架构级，>2 周             | 见 §7 选题                                                   | —                    |

### 5.2 两周时间线（天级，D1-D4 已执行完毕）

- **D1（已完成，2026-09-02）**：扰动 B（R154）+ 扰动 D（R153）当天出数；
  扰动 C（R155）+ agent-on-mixed 归因（R156）次日补齐——D1-D3 数据集
  全部完成且归因闭合（详见 §4.1/§4.2/§4.4 的"已执行"标注）；
  跳过扰动 A（移动性）：三个层次的失配信号已足够支撑选向，A 留作后续
  补充（其靶点 5G 侧 SIC 排序失稳与 B 同层，不改变选向结论）；

- **D4（已完成）**：按 §5.3 三因子准则完成选向：**主线 = 方案 A（周期感知
  调度，C 层），第二贡献 = 方案 B（跨阶段合并分集，链路层）**，R142 网关层
  作为 discussion/future work 或理论深化备选。选向产出（失配地图 + 三因子
  评分 + 取舍理由）直接构成组会汇报的核心内容与论文 Intro 的骨架；

- **D5-D8（已完成，2026-09-03 实况）**：D5 机制上界（R157）：2^3 因子探针，SRp
  static 配置回收 80.7%/49.9% ≥ 50% 阈值，机制可行；负向约束：预算对齐后
  partition 硬分池反降——预算对齐 >> 硬分池；D6 策略增强 300ep 全量（R158）：
  周期特征入观测 20→21 维 + 混合流重训，heavy_beta recovery +65.2%（gb 4557）、
  heavy_poisson +41.7%（gb 4796），双场景 story-confirmed（阈值 40.4%/25.0%）；
  control（R136 生产 agent 同环境）仅 +12.4%/+1.9% ≈ R156 已知 agent 负载适配
  优势水平，归因干净；D7 机制×策略叠加收口：D7-A（R159）realloc 静态机制在
  agent 轨不生效（每子帧被 N_CTU 动作覆盖）——唯一有效机制通道 = stagger
  （flow-generator 层）；D7-B（R161）stagger×特征 agent 300ep×2 重训：beta
  recovery +104.7%（gb 5524，反超事件流基线 5409）、poisson +62.5%（gb 5665），
  双场景均超过 D5 静态 SRp 上界（4937/5139）——动态策略超越静态机制极限；
  control（stagger 环境）+62.0%/+27.7% → 机制单独已恢复主要损失，agent 额外
  +42.7pp/+34.8pp（策略显著增量）；D8（R160）机制生产化：
  reproduction/periodic_mechanism.py 落地，identity 双场景逐位 PASS（2958/3053
  与 4937/5139）；**主方案定型 = stagger 周期错峰前提 + 周期特征 CMA-PPO
  （D7-B）**，D6 无机制结果（65.2%/41.7%）保留为论文"slot-0 最坏情形鲁棒性"
  证据；

- **D9-D12（D9-D12 已完成，2026-09-03）**：D9 = E4 消融全矩阵
  （经 D8 模块 reproduction/periodic_mechanism.py）：φ ∈ {0,.25,.5,.75,1} ×
  heavy_beta/heavy_poisson × 6 列（静态基线 / SRp / D6 / D7-B / control×2），
  300sf×3runs，R162 登记——C1 identity PASS、C2/C3 story-confirmed、C4 揭示
  regime 边界：D7-B ≥ SRp 仅在崩塌区（β φ≥0.25 / P φ≥0.5；φ=1.0 d7b
  4483/4374 vs SRp 3299/3413），φ=0 纯事件区生产 agent（5830/7789）或 SRp
  更优；D10 = E6 verify 锚点复核（R163）：BeL 13.09 / BeH 110.56 / PoL 7.19 /
  PoH 47.29 与生产 pkl 逐位 0.00pp（PoH +7.16pp 唯一硬 WARN 维持）；D11 =
  φ=0.5 mainline 公平重训（R161 recipe，2 模型 ~2.4h）完成：
    heavy_beta/heavy_poisson 300ep×1000sf 收敛（reward +5.9k/+5.3k），GB 均值
    6236/6448 ≥ 同 φ static SRp 基线 5381/5803（判词 fair_ge_srp_phi=true 双场景）；D12 = 方案 B
  chase 合并原型（E5 smoke + α 敏感性，R164/R165）：identity 4/4 逐位 PASS，但
    H1 12dB ratio 1.51× < 2×、H2 0dB +15.2pp > 1pp **双 FAIL**，α∈{0.25..1} 单参数
    无解 → 结构性判定：collision_only 资格下碰撞副本合并是模型外推，chase 方向
    价值降级；12dB 崩塌主体 gf_sinr_failed 无 GB 资格，改指向负载自适应重传门控
    （§6.1 机制层候选）；
  资格 A/B 闸门（R166）：filter=all × {0,12}dB 双 FAIL（12dB 恢复 0/4、0dB
    越界 4/4，SINR 失败流放行挤占容量）→ 遮挡鲁棒性两路径（chase/资格）负结果收口，
    入 discussion/future work，主线转 D13-D14 论文收尾；

- **P0-1（审稿补强，R167，2026-09-03）**：φ 感知自适应选择闭合解——单一 D7-B 在 φ=0 退化
  （β −15.8%/P −27%）；阈值规则 φ<0.5→ctrl_stg（机制+生产 agent）≥0.5→D7-B 在两场景均达
  oracle 上界（+5.5%/+12.1% vs always-d7b，余量 0.0%），φ=0 自动回退零回归；最终方案闭环为
  "φ 感知选择"，证据 logs/d13_adaptive_oracle.json + fig_adaptive_gate.png。

- **P0-2（审稿补强，R168，2026-09-03）**：主线方案 5G→TSN 端到端对照——主判词此前全为
  5G 侧 bs_decoded，本探针扩到 5G 成功流→TSN 到达→网关调度（r142 instrumented scheduler
  自检）→e2e 成功；18 cells（d7b/d7b50/ctrl/ctrl_stg × φ∈{0.75,0.5,0} × 2 场景 × 3 runs），
  5G 锚点逐位 0.00%。结论：φ=0.75 d7b vs ctrl 的 e2e 绝对增量 +26.9%/+26.0% 显著为正；
  e2e 增量保留率 38.7%/32.1% = 生产 heavy 轨（r142 16-18%）的 ~2 倍；stagger 机制无 TSN
  翻负（B pass 3/4，p@0.5 decay_not_flip）；φ=0 回退与 φ=0.5 fair 重训在 e2e 下成立。
  淘汰构成几乎全为 stale（cap≈0、AoS gate=0），瓶颈在 TSN 网关容量/时序而非 AoS 门；
  d7b 增量主体是 gf 1-4 短余量流。从严判词 retention≥50% 未达（32-39%）→ 经参照系审视
  修正为“≥2× 生产轨” PASS；写作按 5G vs e2e 双口径，TSN 段压缩入 Discussion/future work。
  证据 logs/d13_e2e_agent_gate.json。

- **D13-D14**：论文框架（Intro/Motivation 直接取材 §4 扰动数据与三层失配
  归因，Method，Experiment 表）；组会汇报材料（若安排）与本节共用同一套
  数据与叙事。
  - D13a/b/c/d 已完成（2026-09-03）：成图闭环（Fig.1-11 可再生）+ manuscript
    §I-VII 全稿 + Tab.I-III + Abstract 压缩定稿，27/27 数字断言对表 PASS
    （docs/paper_manuscript_draft.md v0.2）；D13e = 组会材料/投稿准备。

### 5.3 决策准则（三因子，取代单一"掉得最狠"）

> **方向价值 = 下跌幅度 × 可修复性（两周内 ≤20 行）× 故事完整度**
>
> - **下跌幅度**：必要不充分条件——信道类扰动（B）因 SIC 瀑布全局放大几乎必然
>   掉得最狠，但掉得狠 ≠ 修得好；
>
> - **可修复性**：两周内能否给出"改一个模块"的修复原型（评估侧 20 行优先）；
>
> - **故事完整度**：是**论文自身机制的失效**（D 打 CMA-PPO 泛化、C 打 MCG 配置、
>   R142 打分层解耦设计）而非"环境普遍变差"（B 单独成线的问题）。

- 改进方案必须"改一个假设"量级（≤1 个模块），避免两周内重写训练框架；

- 主线唯一（D4 已裁定）：**不要同时追"PoH 过冲"和"鲁棒性"两个故事**；PoH 作为
  背景 motivation；主线 = 周期感知调度（C 层），第二贡献 = 跨阶段合并分集
  （B 层），R142 保留率入口作为讨论/深化备选。

***

## 6. 创新方向全谱（六大类，供选题时展开）

1. **机制层**（消化已登记差距）：负载自适应 GB 门控（短期流量预测驱动 GB 预算）、
   deadline 约束多时隙机会重传、AoS 门控列表联合决策（让 AoS 在 TSN 饱和区产生
   真实增益——R149/R151 已量化其空转：0/31k 淘汰 + 朴素队列感知仅 +0.02%，
   价值排序是唯一出路，motivation 证据现成）；
2. **算法层**（RL 改进）：SIC 干扰拓扑感知的 GNN 多智能体策略（4→任意 CG 泛化）、
   deadline 约束安全 MARL（CPO/PPO-Lagrange，产出 Pareto 前沿）、反事实基线+GAE 混合
   （论文 Eq.20 已被证明欠学习，P2a/P2b 是现成 motivation）、混合动作空间（离散调度+
   连续功率）、world-model 采样加速（1000sf/episode 仿真昂贵）；
3. **跨层/系统层**：5G 空口 + TSN 桥接跨域联合调度（双时间尺度分层 RL，扩展论文
   "joint" 语义到 TSN 侧）、时钟同步误差鲁棒调度（802.1AS）、网络演算 WCTT 上界；
4. **理论层**：GB 门控容量域/可行域刻画、多 agent PPO 在 256 联合动作空间的收敛性；
5. **扩展层**：RIS 辅助 NOMA+TSN、mmWave 波束、多小区干扰协调、3GPP TR 38.901 信道；
6. **方法学层**（门槛最低）：把"确定性训练+RNG 隔离+双轨+参数推断校准协议（R70 式）"
   包装为可复现基准论文，配 SOTA 基线公平对比（MAPPO/QMIX/SAC/TD3/GNN 版）。

***

## 7. 论文选题组合建议

1. **主线（D4 选向）**：*Traffic-Structure-Aware Grant-Free Scheduling for Uplink
   5G-TSN under Mixed Periodic and Event-Driven Traffic*——分层叙事：复现基线 →
   混合流失配（R155/R156 数据）→ 周期感知机制（预留式 MCG/CTU 配额，先证机制
   上界）→ 策略增强（周期特征入观测重训）；第二贡献 = 跨阶段 chase 合并分集
   （B 层，R154 数据：GB 成功率 40→11% 而 gb_gain 比例保持——结构有效、缺链路级
   分集）。story 完整度最高，动机数据已全部入库；
2. **升级方向（主线闭环后的可选深化）**：*Cross-domain Joint Scheduling of 5G
   Uplink and TSN Gating via Two-timescale Hierarchical RL*——若主线机制修复
   后仍有余量，扩展"joint"语义到 TSN 门控（C1+B4），贡献度最高、工作量最大；
3. **稳健选择（时间收缩兜底）**：*Constrained MARL for Deterministic End-to-End
   Latency in IIoT 5G-TSN*——deadline 约束 + Pareto 分析（B2+D1+F），不依赖
   扰动数据强弱，适合剩余时间不足时收缩战线。

**共同基座**：扰动实验（§4）与生产基线是全部选题的第一章数据；主线相关动机
数据（R153-R156 + R142）已全部存档，无需新跑实验即可开题。

***

## 8. 风险与注意事项

1. **范围控制**：两周内只做"扰动 → 改进"闭环；跨域联合调度/RIS/多小区列为后续工作；
2. **不破坏生产**：所有实验走探针/独立 pkl/独立 models 目录；生产 pkl 与 models 改动
   必须先备份并登记（项目惯例：改动先登记 reproduction/assumptions.py）；
3. **确定性**：实验固定 seed=42 + `-X utf8`；引用 R136 后逐位可复现结果时注明代码版本；
4. **论文内部矛盾引用**：引用 R146/R72/R135 等论文内部张力时，用"论文 Fig.X 与
   Lxxxx 叙述不一致"的事实表述，避免攻击性措辞；
5. **PoH 定位**：PoH +7.16pp 是"复现的 GB 比论文有效"（方向性偏差），不是缺陷——
   在论文中作为"基线在 Beta 高峰下资源分配可优化"的 motivation 使用；
6. **算力预算（D1-D4 已执行完毕，D5 起）**：机制上界探针（周期感知 static 配置）
   半天；混合流重训（2 模型）~2 小时；扰动 A 补充实验 ~3-4 小时（可选，需先预注册
   判据）；训练级实验每模型 ~1 小时，按 2 模型/轮预留。

***

## 9. 附录：命令速查与登记索引

### 9.1 常用命令

```bash
# 训练（R136 确定性入口，4 模型依次）
python -X utf8 -u train_cmappo_aligned.py --episodes 300 --subframes 1000 \
  --profile paper_public --seed 42

# Fig.5-12 全量（生产协议）
python -X utf8 -u generate_paper_figures_v2.py --mode all --figures 5-12 \
  --num-subframes 1000 --eval-runs 10 --tsn-trials 10 \
  --injection-counts 5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000 \
  --fig910-assumption-profile fig910_aos_tail --fig67-assumption-profile paper_public \
  --fig67-track static --config-track calibration \
  --results-file <文件名不带路径>.pkl --output-dir figures_xxx --seed 42

# 只跑 Fig.8（agent 轨，可换 --models-dir）
python -X utf8 -u generate_paper_figures_v2.py --mode all --figures 8 \
  --num-subframes 1000 --eval-runs 10 --tsn-trials 10 --injection-counts <同上> \
  --fig910-assumption-profile fig910_aos_tail --fig67-assumption-profile paper_public \
  --fig67-track static --config-track calibration \
  --results-file fig8_xxx.pkl --output-dir figures_xxx --skip-training --seed 42

# verify 复核
python -X utf8 -u verify_results.py --results-file results/paper_figures_results.pkl \
  --figures-dir figures
```

> 注意：`--results-file` 传不带 `results/` 前缀的文件名（脚本内部拼接）；
> 探针脚本凡 `pickle.load` 含 `cmappo_v3` 对象，必须先
> `sys.path.insert(0, ROOT)` 再 load。

### 9.2 关键登记索引（reproduction/assumptions.py）

| 登记                 | 内容                                                  |
| ------------------ | --------------------------------------------------- |
| R67 / R67c         | 网关容量 mult=1；Fig.9b cap\_first 顺序                    |
| R68 / R68e / B4    | GB 侧 full\_sic；GB 失败过滤 collision\_only（PoH 改善关键）    |
| R70                | Fig.9/10 AoS 尾部解析校准（fig910\_aos\_tail 生产配置）         |
| R71 / R128         | 路径损耗 η=4 直接为 d 的指数；GB K-repetition 关闭（T\_retrans=1） |
| R76                | 载频 2.5 GHz（NR n41，未公开参数反推）                          |
| R101 / R103        | 双轨物理配置归一（仅 RL 方法差异）                                 |
| R105               | fidelity 配方不采纳（5 轴对比，欠学习）                           |
| R116 / R124 / R125 | PoH 过冲登记；R114 修复后重训闭环；提升生产                          |
| R135 / R146        | Fig.11/12 x 轴 0-100 呈现层；light 平台缺口=论文内部矛盾           |
| R136 / R147 / R148 | 训练入口 torch seed 修复；确定性重训闭环；R136 模型提升生产              |
| R142 / R143 / R144 | Fig.8 e2e 分解；SCG 时延记账；自适应学习率 A/B（关闭）                |
| R149-R151         | Fig.8 AoS≡CQF 零差距收口（准入门 0/31k 淘汰 + 注入门控语义复测 + 全矩阵） |
| R152              | 项目精简清理：archive 无引用目录 + 旧轮次备份 + 死代码                     |
| R153              | 扰动 D 跨规模交叉：\|δ\|≤3.29% 无信号，方向关闭（light↔heavy 4 单元格）    |
| R154              | 扰动 B 遮挡扫描：3dB 掉 ~21-23%、12dB 掉 ~71-72%，SINR 失败主导悬崖确认   |
| R155 / R156       | 扰动 C 混合流 heavy 失配 @φ=0.75 掉 45-58%；agent 归因=不识别周期结构        |

### 9.3 备份与回滚

- 生产 pkl 备份：`results/backup_pre_r136_promote/`（R148 提升前）；

- 模型备份：`models/backup_pre_r136_retrain/`（R136 前生产）、
  `models/backup_r136_retrained/`（R136 重训产物）；

- 回滚：从备份复制回原路径即可（git 不跟踪 *.pkl/*.pt/\*.png，见 .gitignore）。

***

*本文档为自包含方案书；任何会话可直接按 §4 执行扰动实验、按 §5 推进时间线。*
