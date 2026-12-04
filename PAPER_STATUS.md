# 论文状态

**当前阶段：代码、跨栈验证、硬实时 C99 内核及全部物理隔离证据包（主盲测基准 `v7 CERT16` + 定向复现包 `v7.1` / `v7.2` / `v7.3` + 零新切片收口补丁 `v7.3.1 Post-Closure Surgical Patch`，合计 `291/291` SHA-256 锁）均已完成加密锁定、跨平台（Linux `gpu3` + Windows）核验与本地 Git 跟踪；程序阶段彻底封板，可随时开展 6 页 IEEE ICC / GLOBECOM 正文撰写。**

## 0. 方法论锚点与防确认族通胀结构（回应 `S1-4`）

- **唯一主盲测基准（Sole Primary Blind Benchmark）**：单次空目录零缓存盲测 **`CERT16 [2768..2831]`**（`N = 64`，`19/19` 锁，`Op1..Op4 = 4/4 True`，`Global Holm m=12: 10/12`，`ALL_V7_CONFIRMATORY_PASS = False` 原样披露 `C02 vs LinearIdx [+1.01 pp, Holm=0.0630]` 与 `C08 vs FixedR3 [+1.09 pp, p=0.3605]`）作为全篇论文的**唯一主盲测确认基准（`Table 1`）**。
- **定向验证与跨栈复现切片（不替代 `CERT16`、不再开启第 5 个评估切片）**：
  - `DEV_HELD64 [1200..1263]`（`v7.1`，`Holm m=3: 2/3, ALL=False`）：独立参数化 6 子带 EESM + LDPC BG2 码块分段信道移位复现；
  - `HELD_CONF64 [1300..1363]`（`v7.2`，`Holm m=4: 4/4` + 透明勘误存档）：10 种子零回退 VQ 首轮确认与 C++17 跨栈对账；
  - `CONF_CLEAN64 [1400..1463]`（`v7.3` + 零新切片补丁 `v7.3.1`，`Holm m=4: 4/4 True`，`v7.3.1` 协议加锁后 **`0` 代码修改**）：10 种子双层 `LGQP_QMIX_2Tier`（含真正非空操作完整 `OARC-v5` 外壳对照与 `2x` 训练预算 `1,920` 轮/种子收敛曲线）、10 种子连续校准 `Becker2025_HybridCG`、全 `11` 类策略 `0 / 528` 授权失配且修复 `BLER20-Imp` 积分饱和的独立 C++17 `v7.3.1` 协议栈。
- **与 `THESIS_GOALS.md` 工业背景衔接（回应 `Side-Question #4`）**：早期 `AGV` 长/短报告分段实验（`agv_report_grants_v1_20261115`）上各基线规则已接近 `100%` 饱和，故主实验采用更具资源竞争区分度且保留相同 `1,000 B` 多 TB 分段结算与严格周期硬期限特性的三类工业混合流基准（`motion_plc` 周期硬控制 + `1,000 B` 多 TB `vision_sensor` + `async_event` 异步事件流）。

## 1. “1 项核心贡献 + 1 项支撑贡献 + 验证与边界”正文结构

1. **核心贡献 `CORE-1`（约 70% 篇幅）——因果异构 VQ 引导 + 槽位对齐零回退逐消息精确信用的高自治 RL 调度**：
   - 在严格因果控制面反馈（`pub_ns < cut_ns`）下，`SlotAligned_v72_ZeroFallback_VQ`（`960` `TRAIN` 轮/种子，全 10 种子 `8,880` 训练回合 `0` 指针回退）实现 **`100.00%` 标称与无屏障 Raw SLA**、**`0.21%–0.29%` 极低批次改写率（`>99.7%` RL 自治）**；
   - 在唯一主盲测 `CERT16` 上显著胜 `CausalExactBnB_v2 (+2.01 pp)`、`HybridSlack (+1.49 pp)`、`NoVQ_lam6 (+4.51 pp)`、`VQDPP (+8.40 pp)`、`MLWDF (+9.18 pp)`、`CG (+20.87 pp)`；
   - 在外部文献与跨栈复现切片 `CONF_CLEAN64 [1400..1463]` 上（`10-vs-10` 种子），显著胜同采集器 `NoVQ_v71_lam6.0`（**`+5.27 pp` AET**）、10 种子双层价值分解多智能体 `LGQP_QMIX_2Tier`——**无论是无屏障 `Adapt`（`+5.76 pp`）、赋予完全相同 `OARC-v5` 自适应屏障 + `CausalTSCAI v2` + `OARC-LA-VQ` 外壳的 `FullOARCShell`（`+6.00 pp [+4.81, +7.19]`, `64/0/0, p < 1e-4`；`QMIX` 需 `19.11%` 屏障改写才拉回 `99.64%` SLA，改写率高出主臂 `73×`），还是给予 `2.0×` 训练预算（`1,920` 轮/种子 + 完整 `5s` 验证）的 `2xBudget_Adapt / FullOARCShell`（主臂以一半训练预算仍胜 `+5.93 pp / +6.26 pp`, `64/0/0`）**——以及标称工况下 10 种子两阶段混合 `Becker2025_HybridCG_DynResidual`（**`+9.94 pp` AET**；明确限定 `Becker2025` 为标称静态 CG + 动态残差对比，其压力退化源于无跨层链路自适应而非标称失配）。
2. **唯一支撑贡献 `SUPP-1`（约 20% 篇幅）——共享 VQ 欠账耦合跨层链路自适应（`OARC-LA-VQ`）与 `< 500 µs` 零堆分配原生 ISO C99 执行可行性**：
   - `OARC-LA-VQ` 在 `CERT16` `m0-OLLA` 净增 **`+38.28 pp`**，在 `CONF_CLEAN64` 独立 EESM 上将 `QMIX FullOARCShell` 的 `EESM-OLLA / EESM-BLER20` 从 `16.88% / 4.38%` 拉升至 **`99.22% / 69.69%`**；
   - 统一零堆分配 ISO C99 内核 `oarc_v5_native_kernel_v73`（`225p`: `1,888 B` 静态上下文；`909p`: `7,376 B` 静态上下文）与 Python 参考核逐比特一致，`12,240` 批次经验实测 `32 UE` 拥塞下 `P99 = 8.29 / 24.31 µs`、`Max = 195.82 / 37.04 µs`，**`> 500 µs` 严格为 `0 / 12,240`**（明确表述为被测平台经验时延 + 解析最坏操作上界，不宣称形式化 RTOS WCET 认证）。
3. **验证与适用边界 `VER-1..4`（约 10% 篇幅）**：
   - **`VER-1`（`11` 类策略 `0 / 528` 失配的独立 C++17 `v7.3.1` 协议栈与全对齐 `BLER20`）**：修复 `v7.3` C++17 外生脉冲 `target_bler=0.10` OLLA+LA 积分饱和与 $\mathbb{E}[\max(X,0.20)]=26.7\%$ 偏差后，C++17 `cpp_16ue_bler20_imp` 主臂达 **`79.69%`**（与 Python `imp_high_bler_20pct` **`79.84%`** 仅差 **`0.16 pp`**！`909p DeepMLP_VQ` C++17 `72.50%` vs Python `71.56%`），同时主臂在 C++17 `cpp_16ue_nom` 胜 `NoVQ6` **`+5.93 pp`**、胜 `QMIX 1x/2x FullOARCShell` **`+5.45 / +5.92 pp`**；
   - **`VER-2`（跨骨干泛化与运行点角色边界）**：严格 `override <= 1.0%` 自治约束下 `SlotAligned_OARCv5_225p_VQ`（`0.26%` 改写）唯一入选双档案，`909p DeepMLP`（`4.00%` 改写）明确定位为验证 **VQ 前沿外移跨骨干普适性**（`+8.87 / +8.68 / +8.13 pp`），不包装为 `<=1%` 自治推荐运行点；
   - **`VER-3`（`Shield` 不可行边界）**：虽 `Shield_v72_Strict10` 标称表面 AET 略高（`75.55% vs 73.72%`），但其改写率高达 **`11.44%`（超 `<=1.0%` 自治上限 `11×`、较主臂高 `44×`）** 且 `OLLA-Shock` 退化（`82.81% vs 93.44%`），属违背高自治目标的不可行点；确定性单种子规则（`GateEDF`、`CG_Type1_PF`）仅作诊断参考，不纳入 `10-vs-10` 确认检验；
   - **`VER-4`（`BLER20` 单链路因果边界）**：Python 与修复版 C++17 一致稳定在 `~77%–84%`（松弛仅保保护流非因果参考线 `96.88%`），`>99%` 超高可靠需结合多 TRP 宏分集或 PDCP 复制。

## 2. 推荐投稿图表入口

- 最终 `CERT16` 主基准锚定图表与无常量单切片总表：[`docs/figures_v7_3_1_final/README.md`](docs/figures_v7_3_1_final/README.md) · [`TABLES_V7_3_1_CERT16_ANCHORED_FINAL.md`](docs/figures_v7_3_1_final/TABLES_V7_3_1_CERT16_ANCHORED_FINAL.md)（配合 `v7.3` 硬实时 C99 与运行点图 [`docs/figures_v7_3_maintrack/README.md`](docs/figures_v7_3_maintrack/README.md)）。
