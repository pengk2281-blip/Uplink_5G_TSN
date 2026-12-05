# 外部评审与主会核查指南（`CERT16` 唯一主盲测锚定 + `v7.1..v7.4` 全链路 `301/301` SHA-256 锁）

本文件为 IEEE ICC / GLOBECOM 审稿人与独立复现者提供最短核查路径。当前仓库包含严格物理隔离、总计 **`301` 个文件 SHA-256 锁定**（`189` 早期锁 + `19` `v7 DEV` + `19` `v7 CERT16` + `14` `v7.1` + `19` `v7.2` + `19` `v7.3` + `12` `v7.3.1` + `10` `v7.4`）且自 `v7.3` 起**零新评估切片膨胀**的完整证据链：

1. **唯一主盲测确认基准 `v7 (OARC-v5) CERT16 [2768..2831]`（Sole Primary Blind Benchmark）**：单次空目录零缓存执行，`19/19` 锁，自生成后零字节修改；`Op1..Op4 = 4/4 True`，`Global Holm m=12: 10/12`，`ALL_V7_CONFIRMATORY_PASS = False` 原样披露（`C02 vs LinearIdx +1.01 pp, Holm=0.0630`；`C08 vs FixedR3 +1.09 pp, p=0.3605`）。
2. **跨信道模型移位复现包 `v7.1`（`DEV_HELD64 [1200..1263]`，`14/14` 锁）**：独立参数化 6 子带 EESM + LDPC BG2 码块分段移位验证，`Holm m=3: 2/3`（`ALL=False` 原样披露 `H3 p=0.9368`）。
3. **历史封板与对账存档 `v7.2` / `v7.3` / `v7.3.1`（`HELD_CONF64 [1300..1363]` & `CONF_CLEAN64 [1400..1463]`，`50` 锁）**：完整保留历史确认结果、C++17 移植修复与 `v7.3` 预锁断言放宽时间线。
4. **纯 RL 作用凸显与解析裕度优化、全 5 秒非发散 QMIX 及显式帕累托终极闭环包 `v7.4`（复用固定切片 `CONF_CLEAN64 [1400..1463]`，`10/10` 新锁，协议加锁后 **`0` 代码修改**）**：
   - **纯 RL 解析裕度优化与零屏障自治（回应 Fatal #1, #2 & Important #6）**：以 1 次 HARQ 重传存活解析阈值 `tau_u0 = 14.60 ms` 替代无条件 `U1` 惩罚，**零运行时屏障纯 RL `HARQSlack_225p_VQ_Raw`（`0.00%` 批次改写）**达 **`100.00%` 标称 SLA** 与 **`75.82%` 异步事件按时送达率（`Async Timely Rate`）**（末轮零选模检查点 `FinalIter` 达 `100.00% / 76.08%`），显著胜**真 `0`-RL 参数纯规则 `FixedPLCPrio_PureVQDPP` `+13.76 pp`**（`p = 1.08e-19`，澄清 `FixedPLCPrio_LearnedRes` 实为在 12/16 UE 上运行我方 225p RL 演员）、胜 **`40` 参数 CEM-RL `LinearIdx_CEM_40p_Raw` `+3.40 pp` 异步及 `+10.83 pp` 3-Stress**（并在 `congested_32ue` 反超至 `83.51% vs 82.41%`、`multicell_ici_surge` 胜 `88.9%/67.00% vs 82.8%/64.05%`）；
   - **全 5 秒时域匹配且原始对偶耦合的非发散 QMIX（回应 Fatal #3 & `S0-1`）**：`5s` 训练 = `5s` 验证 = `5s` 评估 + 乘子耦合步奖励使 `QMIX_2Tier_5s_Stabilized` 10 种子 Huber TD 损失下降（`1.0318 -> 0.8928`）、末轮验证 SLA 保持 **`96.67%`**（根除旧 `21.67%` 后期发散），纯 RL 同时显著胜其 `BestVal (+8.27 pp)` 与零早停 `FinalIter (+7.77 pp)`（均 `p = 1.08e-19`）；
   - **显式帕累托图、6 点屏障曲线与 13 类策略 C++17 双重 BLER 记账（回应 Important #4, #5, #7 & Moderate #8–#10）**：给出同采集器 `NoVQ (lam=2.2..8.0)` 帕累托曲线与 6 点屏障谱，不夸大 `BLER20` 绝对支配；C++17 扩展至 `13` 类策略 **`0 / 624` 快照授权失配**，同时报出 `pre_la_init_bler (18.2%)` 与 `OARC-LA` 补偿后 `emp_init_bler (9.2%)`；统一采用 `Async Timely Rate (%)` 指标名、科学计数法精确符号检验 `p` 值，并界定 `< 500 µs` 为纯 C99 调度推理内核时延。

---

## 1. 三分钟一键只读审计与端到端洁净室源码复现

```powershell
# 1) 只读审计全部六套锁定包（291 既有锁 + 10 v7.4 锁 = 301/301 SHA-256 锁，0 协议后修改，13 臂 0 跨语言授权失配）
python tools/audit_v7_cert16.py
python tools/audit_v7_1_maintrack.py
python tools/audit_v7_2_final.py
python tools/audit_v7_3_final.py
python tools/audit_v7_3_1_final.py
python tools/audit_v7_4_final.py

# 2) 真·端到端洁净室从源码编译 + 鲜活仿真复现（隔离临时目录编译 C99 与 C++17 v7.4，鲜活重跑 Python 与 10 种子×64 回合 C++17 核验零偏差）
python tools/verify_cleanroom_v7_4.py

# 3) 运行 v7..v7.4 全部 31 项核心单元测试
python -m unittest discover -s r20_6g_tsn/tests -p "test_v7*.py"
```

- **6 页 IEEE ICC / GLOBECOM 最终图表与三表入口**：[`docs/figures_v7_4_icc_final/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_4_icc_final/README.md) · [`TABLES_V7_4_ICC_MAINTRACK_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_4_icc_final/TABLES_V7_4_ICC_MAINTRACK_FINAL.md) · [`REPORT_V7_4_RL_PARETO_AND_QMIX_CLOSURE.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/REPORT_V7_4_RL_PARETO_AND_QMIX_CLOSURE.md)。

---

## 2. 全部确认族、负面结果、帕累托边界与勘误透明总账

| 编号 | 角色 / 边界 / 勘误项 | 经 JSON 原件程序化核实的精确结论 | 证据原件 |
|---|---|---|---|
| **`PRIMARY`** | **`v7 CERT16 [2768..2831]` 唯一主盲测基准**（`Global Holm m=12: 10/12`, `ALL=False`） | `Op1..Op4 = 4/4 True`（`100%` Nom & Raw, `0.21%` Ovr, `74.20%` 异步按时率）；原样披露 `C02 vs LinearIdx`（`+1.01 pp, Holm=0.0630`）与 `C08 vs FixedR3`（`+1.09 pp, p=0.3605`） | `summary_v7_cert.json` |
| **`REP-1`** | `v7.1 DEV_HELD64 [1200..1263]` 独立 EESM 移位（`Holm m=3: 2/3`, `ALL=False`） | `H1`（vs `NoVQ6` `+4.33 pp` 异步 / `+40.00 pp` Raw SLA）与 `H2` 通过；`H3` `eesm_nom_raw` `99.38% vs 99.22%`（`p=0.9368`） | `summary_v7_1.json` |
| **`REP-2`** | `v7.2 HELD_CONF64 [1300..1363]` & `v7.3 CONF_CLEAN64 [1400..1463]`（各 `4/4`） | 公开记录 `v7.2` 选择器/C++17 勘误修复，以及 `v7.3` 预锁后放宽一项报告断言（未改选择阈值或实测数据）的时间线；修正 `v7.3.1` 文本笔误（`V46` 旧验证时长为 `4s` 而非 `2s`） | `summary_v7_4.json` |
| **`CLOSURE`** | **`v7.4 CONF_CLEAN64 [1400..1463]` 纯 RL 优化 + 非发散 5s QMIX + 帕累托收口**（零新切片，`0` 锁后修改） | 零屏障 `HARQSlack_225p_VQ_Raw` 达 **`100.00% / 75.82%`**，胜真纯规则 `FixedPLC_PureVQDPP (+13.76 pp)`、胜 `LinearIdx_40p (+3.40 pp)`、胜同采集器 `NoVQ6 (+6.45 pp)`、胜非发散 `5s QMIX BestVal/FinalIter (+8.27/+7.77 pp)`（均 `p=1.08e-19`） | `REPORT_V7_4_RL_PARETO_AND_QMIX_CLOSURE.md` |
| **`SCOPE`** | 帕累托折中、轻载饱和边界与 C++17 / C99 工程范围 | `BLER20` 按效率—鲁棒性帕累托折中呈现；`scale_32ue`（`60.2%` PRB 利用率）标为带宽充裕轻载饱和边界；C++17 定位于独立实现快照与方向一致性验证；`< 500 µs` 严格界定为纯 C99 调度推理内核时延 | `TABLES_V7_4_ICC_MAINTRACK_FINAL.md` |
