# 论文状态

**当前阶段：代码、解析 HARQ 裕度纯 RL 优化、全 5 秒时域对齐非发散双层 QMIX、13 类策略跨栈对账、硬实时 C99 推理内核及全部物理隔离证据包（唯一主盲测基准 `v7 CERT16` + 定向复现与收口包 `v7.1..v7.4`，合计 `301/301` SHA-256 锁，`31/31` 单元测试）均已完成加密锁定与跨平台（Linux `gpu3` + Windows）核验；程序与实验阶段彻底封板，可随时开展 6 页 IEEE ICC / GLOBECOM 主会论文撰写。**

## 0. 方法论锚点与防确认族通胀结构

- **唯一主盲测确认基准（Sole Primary Blind Benchmark）**：单次空目录零缓存盲测 **`CERT16 [2768..2831]`**（`N = 64`，`19/19` 锁，`Op1..Op4 = 4/4 True`，`Global Holm m=12: 10/12`，`ALL_V7_CONFIRMATORY_PASS = False` 原样透明披露 `C02 vs LinearIdx [+1.01 pp, Holm=0.0630]` 与 `C08 vs FixedR3 [+1.09 pp, p=0.3605]`；并查明 `C02` 差距偏窄的精确根因系旧训练器对安全 Vision 授权施加了无条件 `U1` 惩罚，而 `C08` 直接印证自适应屏障在标称下相对固定 `r=3` 无效率增量）。
- **零新评估切片闭环复现（不替代 `CERT16`、不再开启第 5 个评估切片）**：
  - `DEV_HELD64 [1200..1263]`（`v7.1`，`Holm m=3: 2/3, ALL=False`）：独立参数化 6 子带 EESM + LDPC BG2 码块分段移位验证；
  - `HELD_CONF64 [1300..1363]`（`v7.2`，`Holm m=4: 4/4` + 勘误存档）：首轮零回退 VQ 与 C++17 跨栈对账；
  - `CONF_CLEAN64 [1400..1463]`（`v7.3` + `v7.3.1` + **`v7.4` 终极收口**，`v7.4` 协议加锁后 **`0` 代码修改**，`new_evaluation_slice_opened = False`）：完成无运行时屏障纯 RL 解析裕度优化、基线归属正本清源、全 5 秒非发散 QMIX 双向学习曲线、同采集器 `NoVQ` 显式帕累托前沿、`20/24/32 UE` 拥塞与宽带边界、多小区 ICI / 双跳非对齐 TSN 及 `13` 类策略 `0 / 624` 授权失配 C++17 对账。

## 1. 面向 IEEE ICC / GLOBECOM 主会的聚焦贡献与边界叙事

1. **核心贡献 `CORE-1`（约 70% 篇幅）——异构 VQ 引导 + 解析 HARQ 裕度门控逐消息精确信用的零屏障纯 RL 调度**：
   - **主运行点锚定零屏障纯 RL（`HARQSlack_225p_VQ_Raw`，`0.00%` 运行时改写，撤回“自适应屏障”与事后 `<=1%` 改写门槛主宣称）**：利用 3GPP/802.1Qbv 单次 HARQ 重传存活解析裕度 `tau_u0 = 14.60 ms` 消除对拥有 `[14.60, 29.50] ms` 裕度的 `vision_sensor` 的过度 `U0` 挤占，在不改 `225` 参数网络与 C99 内核的前提下，10/10 种子全部达成 `Strict_100pct` 收敛，在 `CONF_CLEAN64` 上以 **`0.00%` 运行时屏障改写**实现 **`100.00%` 标称保护流 SLA** 与 **`75.82% [74.23, 77.16]` 异步事件按时送达率（`Async Timely Rate`）**（末轮零选模检查点 `FinalIter` 同样达 **`100.00% / 76.08%`**）；
   - **正本清源凸显非线性 VQ-RL 相对纯规则、线性 RL、短视组合优化与多智能体 RL 的真实增益**：
     - 胜**真正 `0`-RL 参数纯规则 `FixedPLCPrio_PureVQDPP`**（`62.06%`）达 **`+13.76 pp [+12.12, +15.10]`**（`64/0/0, p = 1.08e-19`；公开澄清旧表 `FixedPLCPrio_LearnedRes` 在 12/16 个 Vision+Async UE 上直接调用了我方训练好的 225p RL 演员，且静态硬锁 PLC 在 `mix_plc_heavy` 下 SLA 崩至 `81.2%`，而纯 RL 保持 `99.8% / 74.12%`）；
     - 胜 **`40` 参数单层 CEM-RL 线性策略 `LinearIdx_CEM_40p_Raw`**（`72.42%` 异步，`76.15%` 3-Stress）达 **`+3.40 pp` 异步按时率（`p = 1.08e-19`）与 `+10.83 pp` 3-Stress**，并在全部受限扩容/干扰/移位场景保持领先（`fixed_res_20ue` `100.0%/67.63% vs 99.5%/61.98%`、`congested_32ue` **`99.7%/83.51% vs 98.6%/82.41%`**、`multicell_ici_surge` **`88.9%/67.00% vs 82.8%/64.05%`**、`eesm_bler20` **`76.7%/32.02% vs 58.3%/29.10%`**）；同时诚实标注 `scale_24ue / scale_32ue`（`106 PRB/slot`，PRB 利用率仅 `60.2%`）属带宽充裕轻载饱和边界；
     - 胜单批精确分支定界求解器 `CausalExact1Batch_BnB_v2` **`+4.72 pp`（`p = 1.08e-19`）**、胜纯规则 `VQ-DPP / M-LWDF` **`+11.69 / +11.66 pp`**、胜 10 种子两阶段混合 `Becker2025` **`+12.04 pp`**；
     - 胜**全 `5s` 时域匹配且原始对偶稳定收敛的双层 `QMIX_2Tier_5s_Stabilized`**（Huber TD 损失 `1.0318 -> 0.8928`，末轮验证 SLA `96.67%`）——无论对比 `BestVal`（**`+8.27 pp`**）、零早停 `FinalIter`（**`+7.77 pp`**）还是等外壳 `FullOARCShell`（**`+8.51 pp`**，均 `p = 1.08e-19`）。
2. **唯一支撑贡献 `SUPP-1`（约 20% 篇幅）——显式效率—鲁棒性帕累托前沿、`OARC-LA-VQ` 跨层自适应与 `< 500 µs` 纯 C99 推理内核**：
   - **帕累托呈现（不夸大支配）**：以同采集器 `HARQSlack_225p_NoVQ (lam = 2.2, 4.0, 6.0, 8.0)` 与 6 点运行时屏障曲线（`No-Barrier Raw, r=0,1,2,3, Stress-Backstop`）显式刻画权衡——在达标区间 VQ 相对同采集器 `NoVQ (lam=6.0)` 净增 **`+6.45 pp` 异步按时率（`p = 1.08e-19`）**，而可选压力保险丝 `Stress-Backstop` 仅以 `0.23%` 标称改写将 `BLER20` 从 `69.53%` 提升至 `80.31%`；同时如实指出极端 `BLER20` 下牺牲 `13.76 pp` 标称效率的静态硬抢占规则可达 `79.69%`，二者呈帕累托折中而非绝对支配；
   - **纯 C99 调度推理内核时延界定**：明确 `< 500 µs` 指**零堆分配 ISO C99 调度推理内核耗时**（不含 OS 套接字与物理层基带），`225p` 内核在 `32 UE` 拥塞下 `12,240` 批实测 `P99 = 8.29 µs`、`Max = 195.82 µs`（`0 / 12,240` 超时），且与 `HARQSlack_225p_VQ` 决策逐比特一致。
3. **验证与适用边界 `VER-1..3`（约 10% 篇幅）**：
   - 独立编译 C++17 3GPP-MAC/8-HARQ/802.1Qbv 仿真栈扩展至 **`13` 类策略 `0 / 624` 快照授权失配**，同时记录 `OARC-LA` 补偿前 `pre_la_init_bler = 18.2%` 与执行后 `emp_init_bler = 9.2%`，诚实定位于**独立实现快照一致性与闭环方向一致性验证**（不冒充第三方协议栈等价证明）；
   - 完整保留 `CERT16 (10/12)`、`v7.1 (2/3)`、`v7.3` 预锁断言放宽时间线及旧 `V46` `4,000 ms` 验证时长修正台账。

## 2. 唯一推荐投稿图表与三表入口

- 6 页 IEEE ICC / GLOBECOM 最终图表与三表总包：[`docs/figures_v7_4_icc_final/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_4_icc_final/README.md) · [`TABLES_V7_4_ICC_MAINTRACK_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_4_icc_final/TABLES_V7_4_ICC_MAINTRACK_FINAL.md) · [`REPORT_V7_4_RL_PARETO_AND_QMIX_CLOSURE.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/REPORT_V7_4_RL_PARETO_AND_QMIX_CLOSURE.md)。
