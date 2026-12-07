# 论文状态

**当前阶段：核心算法全面升级为 100% 免类别名、零运行时改写（`0.00%` override）的 246 参数预测型虚拟队列约束强化学习调度器 **`PredVQ-RL`（`v8`）**，并已完成全库最后一块未触碰处女盲测切片 **`CERT18 = cert[2896..2999]`（`N = 104` 回合 × `10` 种子）** 单次执行（零锁后修改、零重训）、独立 C++17 `v8` 7 工况及同步同实现方差分解、洁净室 `max_dev = 0.00e+00` 复现、全链路 **`326/326` SHA-256 锁定证据链**（`313` 历史 `v4..v7.6` 锁 + `13` `v8` 锁），以及严格 6.00 页 IEEE ICC / GLOBECOM 主会正式英文投稿终稿包（[`paper/icc_globecom_maintrack/main.tex`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.tex) + [`main.pdf`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.pdf)，通过 `tools/verify_paper_numbers.py` 全量 `145/145` 数值溯源、`51` 精确锚点、`28` 组同现语义绑定、`0` `Overfull \hbox`、`0` 内部代号泄露与严格 `6` 页限长核验）。**

## 0. 数据集角色严格分离与多切片透明披露契约

- **最新主方法 `PredVQ-RL`（`v8`）的唯一独立处女盲测基准**：**`CERT18 [2896..2999]`（`v8`，`N = 104` 回合，`13/13` 新锁）**——在 `TRAIN [0..911] -> DEV64 [1016..1079]` 完成全部算法迭代、10 种子正式训练与隔离 `--dry-run-smoke` 并加密锁定 `PROTOCOL_V8_CERT18_LOCKED.md`（SHA-256 `566ca6bd5cc235ef...`）后单次执行，零锁后代码修改；预注册单一全局主族 **`Global Holm-Bonferroni (m = 6, FWER <= 0.05): 5 / 6` 通过**（如实披露 `H1` `3-Stress` `+4.39 pp` `p_boot = p_Holm = 0.0602`，精确符号检验 `66/24/14, p = 3.14e-09`）。至此 `cert[2768..2999]` 全部三块确认切片已按序完整收口，**不再开启任何新盲测切片**。
- **历史两代主臂盲测存档（完整保留、不覆盖、不混用，正文透明披露）**：
  - **`CERT17 [2832..2895]`（`v7.5`，`N = 64`，`9` 锁 + `v7.6` `3` 锁）**：上一代单 TB 阈值门控 `HARQSlack_225p_VQ` 的单次盲测（`Global Holm m=5: 5/5 True`，留存宽带轻载 `24/32 UE` 反超与混合截止期静态规则领先两项待解短板，已在 `v8` 彻底根除）；
  - **`CERT16 [2768..2831]`（`v7`，`N = 64`，`19` 锁）**：早期无条件 `U1` 惩罚版本 `SlotAligned_v7_Adapt` 的历史盲测（`Global Holm m=12: 10/12`，公开保留 `C02 vs LinearIdx [+1.01 pp, Holm=0.0630]`）。
- **历史开发修订与移位切片**：`DEV64 [1016..1079]`（开发与 C99 时延评测）、`DEV_HELD64 [1200..1263]`（`v7.1: 2/3`）、`HELD_CONF64 [1300..1363]`（`v7.2: 4/4`）、`CONF_CLEAN64 [1400..1463]`（`v7.3..v7.4`）。

## 1. 面向 IEEE ICC / GLOBECOM 主会的聚焦贡献、实证突破与诚实边界

1. **核心算法贡献——100% 免类别名、零运行时改写（`0.00%`）的 HARQ 存活预测型虚拟队列约束强化学习（`PredVQ-RL`）**：
   - **多 TB 因果 HARQ-TAS 存活模型**：统一单 TB 完成授权与多 TB 非末片分段递归，闭合导出各槽位重传存活概率 $\pi_{\mathrm{miss}}(u,p)$ 与推迟风险 $\pi_{\mathrm{skip}}(u)$，并将原有单 TB 1 次重传解析门限 $\tau_{U_0}=(\kappa_{U_1}+1)T_{\mathrm{b}}-t_{\mathrm{cut}}+t_{\mathrm{open}}+d_{\mathrm{q}}+T_{\mathrm{ser}}$ 收纳为精确特例（Proposition 1）。
   - **Huang-Neely 扰动预测虚拟队列 + Page's CUSUM 风险追踪器 $s(b)$**：将精确单步二元漏包二次 Lyapunov 漂移 $(Q_u+0.5)[\pi_{\mathrm{skip}}-\pi_p]_+$ 与保序扰动 $Q_u+0.90 s(b)$ 耦合，由严格因果 Page's CUSUM（$H_0: e=0.10$ vs $H_1: e=0.20$）实时调制 $s(b)\in[0,1.50]$。**零流类名规则、零运行时硬改写（`0.00%` override）**，且**单套冻结权重**扫描固定 $s\in\{0.00, 0.30, 0.65, 1.00, 1.50\}$ 即可连续扫出平滑效率—鲁棒性帕累托前沿（Async `76.51% -> 62.65%`、3-Stress `87.76% -> 91.76%`、$s\ge 0.65$ 达 `0/3,120` 失守），严格支配重训 4 套参数的 `NoVQ` 曲线。
   - **统一动作空间（`U1/skip`）存活信用 + 规模不变 20 维表示（`246p` / `2,048 B` ISO C99）**：在 `U1` 惩罚（$\beta_{U_1}=0.23$）之外闭合 `skip` 漏洞（$\beta_{\mathrm{skip}}=0.14$），并用授权数归一化拥塞特征彻底根除旧版 `24/32 UE` 轻载与拥塞规模退化。
2. **处女盲测 `CERT18 (N = 104)` 完整结果与诚实 `5/6` Holm 裁定**：
   - **`PredVQ_RL_Adapt`（`0.00%` override）**：标称 SLA **`99.94%`（`2/3,120` 失守）**、异步事件按时送达率 **`76.39% [75.62, 77.15]`**、最差 UE **`68.81%`**、`3-Stress` **`88.81% [84.68, 92.44]`**（`InF-BLER20 76.44%`［逐包 CPT `99.31%` / PVI `97.64%`］、`OLLA-Shock 95.29%`、`10s 28%` 恢复 `94.71%`）；末轮零选模 `FinalIter` 达 **`99.87% / 76.48% / 89.13%`**，排除选模高估。
   - **预注册 `Global Holm (m = 6)`（`5/6` 通过）**：
     - **`H1`（vs 无屏障 `NoVQ λ=6` `3-Stress` SLA）**：**`+4.39 pp [-0.13, +10.51]`**，`p_boot = p_Holm = 0.0602`（**以 `0.0102` 窄幅未过 `0.05` 门限，原样诚实披露**；精确回合符号检验 `W/T/L = 66/24/14, p = 3.14e-09`；同期标称 Async 胜 **`+8.32 pp`**、多码块 `EESM-BLER20` 胜 **`+76.4 pp`**）；
     - **`H2`（连续非对齐 `cfg4` vs `StaticClass_CPT_Only` Async）**：**`+3.37 pp [+1.57, +4.90]`**，**`p_Holm = 8.00e-04`**（`104/0/0`，`BLER20 +11.44 pp, p < 1e-4`）— **PASS**；
     - **`H3`（vs `Hard-PLC+VQ-DPP` Async）**：**`+14.42 pp`**，`p_Holm < 6.00e-04` (`104/0/0`) — **PASS**；
     - **`H4`（vs `5s-QMIX+Shell` Async）**：**`+8.97 pp`**，`p_Holm < 6.00e-04` (`104/0/0`) — **PASS**；
     - **`H5`（vs `1-Batch B&B` Async）**：**`+3.27 pp`**，`p_Holm < 6.00e-04` (`104/0/0`) — **PASS**；
     - **`H6`（`PLC-Heavy` vs `Hard-PLC+PredVQ` Async）**：**`+3.34 pp`**，`p_Holm < 6.00e-04` (`103/0/1`，SLA `+9.6 pp`：`99.5% vs 89.9%`) — **PASS**。
   - **多时序与连续契约完整共报（消除选择性报喜）**：在混合截止期 `cfg3` 上 `PredVQ-RL`（`100.00% / 87.05% / 88.17%`）全面反超 `StaticClass`（`85.78% / 86.25%`）与 `Analytic-τ_U0`（`85.79% / 82.98%`），在连续非对齐 `cfg4` 上以 `90.67% / 90.87%` 碾压两者，在分体式 MAC `cfg2 (κ_U1=3)` 上标称 SLA 领先 `+1.35 pp`（`99.13% vs 97.79%`）且 Async/BLER20 持平收敛。
3. **11 场景零重训泛化、C++17 跨栈方差分解与 `<500 µs` C99 推理内核**：
   - **Python 11 场景零泛化失地**：程序化边界检查 `detect_v8_boundaries` 确认 **`0` 个场景**被任何基线超过 `>= 1.0 pp` SLA 或 `>= 0.25 pp` 可行 Async；旧版 `scale_24/32ue` 负差距全部归零（`scale_32ue`: `100.0/94.34% vs Linear-44 99.9/94.31%`），`eesm_bler20` 达 **`84.0%`**（高于 `Shielded 82.6%`、`Linear-44 77.2%`、`Hard-PLC 76.1%`、`NoVQ 7.6%`）。
   - **独立 C++17 `v8` 跨栈对账与同步同实现方差分解**：`8` 类策略 **`0/384` 快照失配**；反转旧版 `32 UE` 落后（`Tight-6`: `+1.84 pp`、`Abundant-8`: `+1.02 pp` vs `Linear-44`）；同步输入同一批 Python 信道与到达轨迹，将 `EESM-BLER20` 跨栈差异精确分解为 **`-17.50 pp` 协议栈机制差**（5-bit Short-BSR 量化填充 + 8 异步 HARQ 进程队列，`84.04% -> 66.54%`）与 **`+6.83 pp` PRNG 抽样方差**（`66.54% -> 73.37%`）。
   - **纯 ISO C99 核实测时延**：`2,048 B` 静态内存、`0` 堆分配，`16 UE` (`12,017` 批) `P50/P99/Max = 4.80 / 8.97 / 13.61 µs`，`32 UE` (`12,024` 批) `10.75 / 17.93 / 23.33 µs`，**`0` 次超 `500 µs`**（对比 eager Python `43.9% / 99.9%` 超时）。
   - **显式诚实边界**：完整披露 `H1 p_Holm=0.0602`、C++17 外生 20% 擦除（`47.6%` vs `Hard-PLC+RL 72.5%`，对比 `PLC-Heavy` 反胜 `+20.1 pp`）、C++17 屏蔽 `1-Batch B&B (72.16%)` / `QMIX+Shell (64.90%)` 标称异步率权衡、内核级 vs RTOS WCET 界定以及单小区仿真范围。

## 2. 6 页 IEEE ICC / GLOBECOM 正式投稿论文与核心证据入口

- **严格 6.00 页 `IEEEtran` 论文与核验脚本**：[`paper/icc_globecom_maintrack/main.tex`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/README.md) · [`tools/generate_icc_paper_figures_pdf.py`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/tools/generate_icc_paper_figures_pdf.py) · [`tools/verify_paper_numbers.py`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/tools/verify_paper_numbers.py)。
- **`v8 CERT18` 锁定产物与审计/洁净室**：[`PROTOCOL_V8_CERT18_LOCKED.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/PROTOCOL_V8_CERT18_LOCKED.md) · [`summary_v8_cert18.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) · [`v8_dev64_gate_and_latency_summary.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_dev64_gate_and_latency_summary.json) · [`V8_CERT18_SHA256_LOCK.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/V8_CERT18_SHA256_LOCK.json) · [`tools/audit_v8_predvq_cert18.py`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/tools/audit_v8_predvq_cert18.py) · [`tools/verify_cleanroom_v8.py`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/tools/verify_cleanroom_v8.py)。
