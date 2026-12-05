# 论文状态

**当前阶段：新主方法家族 `HARQSlack_225p_VQ` 的单次处女盲测确认（`v7.5 CERT17 [2832..2895]`，`0` 重训、`Op1..Op3 = 3/3 True`、预注册 `Global Holm m=5: 5/5 True`）、`DEV64` `5` 点 `tau_u0` 解析裕度敏感性、运行点对称分工、显式泛化边界与全部 `310/310` SHA-256 锁定证据链（含跨版本 `37/37` 项单元测试与 Windows + Linux `gpu3` 双平台洁净室核验）已 100% 闭环封板；程序与实验阶段彻底收口，待用户确认后即可直接撰写 6 页 IEEE ICC / GLOBECOM 主会论文。**

## 0. 数据集角色严格分离与防确认族混淆契约（回应 `S0-1` & `S2 #12`）

- **新主方法家族 `HARQSlack_225p_VQ` 的唯一独立处女盲测基准（Sole Virgin Blind Confirmation of Proposed Method）**：**`CERT17 [2832..2895]`（`v7.5`，`N = 64`，`9/9` 新锁）**——在 `v7.4` 全部 10 种子策略权重与非坍塌 `5s` QMIX 权重 **100% 冻结、零重新训练**，且先于 `TRAIN [0..911] / DEV64 [1016..1079]` 完成 `tau_u0` `5` 点敏感性后单次执行；`Op1..Op3 = 3/3 True`，单一预注册主确认族 **`Global Holm-Bonferroni (m = 5, FWER <= 0.05): 5 / 5 True`（同时报出 10,000 次分簇配对自助法 `p` 与精确回合符号检验 `p`）**。`cert[2896..2999]` 保持未触碰，不再开启任何新 `CERT` 切片。
- **历史旧主臂盲测存档（不冒充新主方法盲测）**：**`CERT16 [2768..2831]`（`v7`，`19/19` 锁）**属于上一代无条件 `U1` 惩罚策略 `SlotAligned_v7_Adapt` 的单次盲测结果（`Op1..Op4 = 4/4 True`，`Global Holm m=12: 10/12, ALL=False`，公开保留 `C02 vs LinearIdx [+1.01 pp, Holm=0.0630]` 与 `C08 vs FixedR3 [p=0.3605]`），在论文方法演进脉络中如实陈述，绝不混作 `HARQSlack_225p_VQ` 的盲测凭证。
- **方法迭代与跨模型移位开发切片（诚实标为 `out-of-training-sample` 开发/修订集，不称独立盲测）**：
  - `CONF_CLEAN64 [1400..1463]`（`v7.3` -> `v7.3.1` -> `v7.4`）：多轮方法修订与消融开发切片（`HARQSlack_225p_VQ_Raw` 在此切片达 `100.00% / 75.82%`）；
  - `DEV_HELD64 [1200..1263]`（`v7.1`，`Holm m=3: 2/3, ALL=False`）与 `HELD_CONF64 [1300..1363]`（`v7.2`，`4/4`）：旧主臂历史移位与封板存档。

## 1. 面向 IEEE ICC / GLOBECOM 主会的聚焦贡献、运行点分工与显式边界叙事

1. **核心贡献 `CORE-1`（约 70% 篇幅）——异构 VQ 引导 + 参数化单次 HARQ 重传存活裕度门控信用的 225 参数 RL 上行调度（在处女集 `CERT17` 上 `5/5` 通过全局 Holm 盲测）**：
   - **清晰双运行点分工（回应 `S1-1`, `S1 #3, #4` & `S2-1`）**：
     - **推荐部署运行点 `HARQSlack_225p_VQ_Backstop`**（标称改写率仅 **`0.21%`**，`99.89%` 授权由纯 RL 直接输出）：在处女盲测 `CERT17` 上实现 **`100.00%` 标称保护流 SLA（`0/1,920` 失守）**、**`76.07% [75.04, 77.01]` 异步事件按时送达率（`Async Timely Rate`）**、`77.19%` 宽带脉冲 `InF BLER20`、`96.56%` `OLLA-Shock`、`88.12%` `3-Stress`、`98.59%` `MultiCell-ICI` 与 `99.69%` 重载 PLC `mix_plc_heavy`；
     - **零屏障纯 RL 自治基准 `HARQSlack_225p_VQ_Raw`**（**`0.00%` 运行时改写**）：`CERT17` 上同样达成 **`100.00%` 标称 SLA** 与 **`76.10%` 异步按时率**（末轮零选模检查点 `FinalIter` 达 **`100.00% / 76.30%`**，证明 `BestVal` 选模零高估偏差），且无需任何事后改写率门槛即可在零屏障下较训练期屏蔽 `Shield_v72_Strict10_Raw` 提升 **`+12.34 pp` `3-Stress`（`86.41% vs 74.06%`）**。
   - **处女集 `CERT17` 单一预注册主确认族 `Global Holm m = 5`（`5 / 5` 全过，回应 `S0-1` & `S1 #8`）**：
     - **`C1`（VQ 机制净增益）**：胜同采集器 `HARQSlack_225p_NoVQ_lam6.0_Backstop` **`+6.53 pp [+4.64, +8.19]`**（`76.07% vs 69.55%`，自助法 `Holm p < 5.0e-4`，符号检验 `64/0/0, p = 1.08e-19`）；
     - **`C2`（对真 `0`-RL 纯规则增益）**：胜真 `0`-RL 参数纯规则 `FixedPLCPrio_PureVQDPP` **`+13.55 pp [+11.94, +14.90]`**（`76.07% vs 62.52%`，`Holm p < 5.0e-4`，`64/0/0`）；同时将 `12/16` UE 调用我方 `225p` RL 演员的 `FixedPLCPrio_LearnedRes` 单列为**内部混合架构消融**（4-PLC 标称异步 `75.63%`、`3-Stress 90.05%`，但在 `mix_plc_heavy` 8-PLC 下因硬抢占饿死 Vision 跌至 **`92.19%` SLA**，低于 `VQ_Backstop` **`99.69%`** `-7.50 pp`）；
     - **`C3`（对 `40p` 单层线性 CEM-RL 增益）**：胜 `LinearIdx_CEM_40p_Backstop` **`+3.80 pp [+2.01, +5.33]` 异步按时率**（`76.07% vs 72.27%`，`Holm p < 5.0e-4`，`64/0/0`）及 **`+6.19 pp` `3-Stress`**（`Raw vs Raw` 亦胜 **`+3.33 pp` 异步 / `+8.86 pp` `3-Stress`**），彻底消除旧 `CERT16 C02 (+1.01 pp)` 遗留短板；
     - **`C4`（对等外壳非坍塌全 `5s` 双层 QMIX 增益）**：胜等外壳 `QMIX_2Tier_5s_Stab_FullOARCShell` **`+8.43 pp [+6.62, +10.15]`**（`76.07% vs 67.64%`，改写率 `0.21% vs 12.08%`，`Holm p < 5.0e-4`，`64/0/0`；`Raw` 亦胜 `QMIX BestVal / FinalIter` **`+8.24 / +7.75 pp`**；同时如实描述 `5s` QMIX 训练曲线存在非单调波动、`3/10` 种子末轮未达 `100%`，定位为“消除后期坍塌的强基线”而非单调理论收敛）；
     - **`C5`（对单批精确组合求解器增益）**：胜 `CausalExact1Batch_BnB_v2` **`+4.65 pp [+3.13, +5.79]`**（`76.07% vs 71.42%`，`Holm p < 5.0e-4`，`64/0/0`）。
   - **参数化解析时序窗口与 `5` 点 `tau_u0` 阶梯平台验证（回应 `S1 #7`）**：由帧结构参数闭合导出单 TB `U1` 仅剩 `1` 次 HARQ 重传窗口 **`[14.60, 14.92] ms`**（`kappa_U0 = 1` vs `kappa_U1 = 2` 批）；`DEV64` 上 `tau_u0 in {12.0, 13.5, 14.6, 16.0, 19.6} ms` 实测精确吻合解析阶梯——欠阈值 `12.0/13.5 ms`（漏保 PLC）使 `Raw` SLA 跌至 `97.66%`、`InF BLER20` 跌 `-9.9 pp`（`66.2% vs 76.1%`），平台区 `14.6` 与 `16.0 ms` **逐比特一致**（`100.00% / 81.47%`），过阈值 `19.6 ms`（误罚 Vision 第 2 批）致异步率与 `EESM-BLER20` 双降。
2. **唯一支撑贡献 `SUPP-1`（约 20% 篇幅）——效率—鲁棒性帕累托前沿、对称信道相关 `Backstop` 机制与 `< 500 µs` 纯 C99 推理内核**：
   - **对称呈现 `Stress-Backstop` 的物理信道依赖性（回应 `S1 #3`）**：在宽带脉冲 `InF BLER20` 与 `MultiCell-ICI` 下，`Backstop` 将保护流 SLA 分别提升 **`+4.38 pp`（`72.81% -> 77.19%`）** 与 **`+1.09 pp`（`97.50% -> 98.59%`）**；而在多码块分段且 PRB 利用率 `>84%` 的 `eesm_bler20` 下，将 `0`-容错 PLC 抬至 `r_stress = 5 = B_plc` 会抢占分片 Vision 帧，使 SLA **回落 `-3.44 pp`（`80.00% -> 76.56%`）**（两者仍均高于 `LinearIdx 70.31%` 与 `FixedPLC_Pure 73.44%`）；
   - **纯 C99 调度推理内核时延界定**：明确 `< 500 µs` 指零堆分配 ISO C99 调度推理内核实测耗时（`32 UE` P99 `8.29 µs` / Max `195.82 µs`，`0 / 12,240` 超时），与 `HARQSlack_225p_VQ` 逐比特一致。
3. **验证范围与显式泛化反例边界 `VER-1..3`（约 10% 篇幅，回应 `S0-2`, `S1-2, S1-3`, `S2 #9..#16`）**：
   - **显式泛化边界（绝不宣称“在全部场景占优”）**：在 `CERT17` 的全部 `11` 个泛化场景中，无任何基线 SLA 超过 `VQ_Backstop`（含 `multicell_ici_surge 98.6% / 66.83%`、`fixed_res_20ue +6.23 pp`、`congested_32ue +1.45 pp`）；但在**带宽充裕轻载扩容 `scale_24ue / scale_32ue`（`106 PRB/slot`，~`60%` PRB 利用率）**下，`LinearIdx_40p`（`92.62% / 94.91%`）与 `FixedPLC_Pure`（`32 UE: 94.35%`）的异步按时率高于 `VQ_Backstop`（`91.65% / 92.97%`）`0.97–1.95 pp`；且在修订集 `CONF_CLEAN64` 的 `multicell_ici_surge` 上静态规则曾略高（`95.3% vs 93.6% Backstop / 88.9% Raw`）；
   - **C++17 跨栈对账与仿真边界**：`13` 类策略 `0 / 624` 快照授权失配，`CERT17` 闭环标称异步率 C++17 `76.72%` vs Python `76.07%`（差 `+0.64 pp`，归因于 SplitMix64 vs SHA-256 PRNG、8-HARQ 异步进程与 5-bit Short-BSR 量化）；`100.00%` 仿真 SLA 严格界定为单小区 `InF-SL` 抽象下 `0/1,920` 失守（`CP95 LB >= 99.81%`），不冒充工业功能安全认证。

## 2. 唯一推荐投稿图表与三表入口（锚定处女盲测 `CERT17`）

- 6 页 IEEE ICC / GLOBECOM 最终盲测图表与三表总包：[`docs/figures_v7_5_icc_final/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_5_icc_final/README.md) · [`TABLES_V7_5_ICC_CERT17_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_5_icc_final/TABLES_V7_5_ICC_CERT17_FINAL.md) · [`REPORT_V7_5_CERT17_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/REPORT_V7_5_CERT17_FINAL.md)。
