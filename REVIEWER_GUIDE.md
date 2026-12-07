# 外部评审与主会核查指南（`v8 PredVQ-RL` `CERT18` 处女盲测 + 全链路 `326/326` SHA-256 锁）

本文件为 IEEE ICC / GLOBECOM 审稿人与独立复现者提供最短核查路径。当前仓库包含严格物理隔离、总计 **`326` 个文件 SHA-256 锁定**（`313` 既有 `v4..v7.6` 历史锁 + **`13` `v8 PredVQ-RL CERT18` 锁**）与跨版本完整单元测试、端到端洁净室复现以及五门禁论文溯源审计的闭环证据链：

1. **最新主方法 `PredVQ-RL`（`v8`，`246p`、100% 免类别名、`0.00%` 运行时改写）的唯一独立处女盲测 `CERT18 [2896..2999]`（`N = 104` 回合 × `10` 种子，`13/13` 新锁）**：
   - **独立盲测与预注册 `Global Holm-Bonferroni (m = 6, FWER <= 0.05)`（诚实 `5/6` 通过）**：执行前加密锁定 `PROTOCOL_V8_CERT18_LOCKED.md`（SHA-256 `566ca6bd5cc235ef...`）并完成隔离 `--dry-run-smoke`，零锁后修改。主方法 `PredVQ_RL_Adapt`（`0.00%` override）达 **`99.94%` 标称 SLA（`2/3,120` 失守） / `76.39% [75.62, 77.15]` 异步按时率 / `68.81%` W-UE / `88.81% [84.68, 92.44]` `3-Stress`**（`FinalIter 99.87% / 76.48% / 89.13%`）：
     - `H1`（vs 无屏障 `NoVQ λ=6` `3-Stress`）：`+4.39 pp [-0.13, +10.51]`，`p_boot = p_Holm = 0.0602`（**原样披露未过 `0.05`**；精确符号检验 `66/24/14, p = 3.14e-09`；同期标称 Async `+8.32 pp`，多码块 `EESM-BLER20 +76.4 pp`）；
     - `H2`（连续非对齐 `cfg4` vs `StaticClass_CPT_Only` Async）：**`+3.37 pp [+1.57, +4.90]`**，`p_Holm = 8.00e-04`（`104/0/0`，`BLER20 +11.44 pp, p < 1e-4`）— **PASS**；
     - `H3`（vs `Hard-PLC+VQ-DPP` Async）：**`+14.42 pp [+13.74, +15.08]`**，`p_Holm < 6.00e-04`（`104/0/0`）— **PASS**；
     - `H4`（vs `5s-QMIX+Shell` Async）：**`+8.97 pp [+8.15, +10.07]`**，`p_Holm < 6.00e-04`（`104/0/0`）— **PASS**；
     - `H5`（vs `1-Batch B&B` Async）：**`+3.27 pp [+2.75, +3.80]`**，`p_Holm < 6.00e-04`（`104/0/0`）— **PASS**；
     - `H6`（`PLC-Heavy` vs `Hard-PLC+PredVQ` Async）：**`+3.34 pp [+2.51, +4.23]`**，`p_Holm < 6.00e-04`（`103/0/1`，SLA `+9.6 pp`：`99.5% vs 89.9%`）— **PASS**。
   - **单模型零改写帕累托前沿与零泛化失地**：同一冻结模型扫描 $s\in\{0.00, 0.30, 0.65, 1.00, 1.50\}$ 实现 `76.51% -> 62.65%` Async / `87.76% -> 91.76%` 3-Stress（$s\ge 0.65$ 为 `0/3,120` 失守，分簇有效 95% Clopper-Pearson 下界 `96.52%` / `98.82%`），严格支配重训 4 套 `NoVQ`；Python 11 个零重训泛化工况 `detect_v8_boundaries` 确认 `0` 场景失地，彻底消除旧版 `24/32 UE` 轻载与拥塞落后。
   - **C++17 `v8` 7 工况对账、同步同实现方差分解与 ISO C99 时延**：`0/384` 快照失配；C++17 `32 UE Tight-6 / Abundant-8` 反超 `Linear-44` `+1.84 / +1.02 pp`；同步轨迹分解 `EESM-BLER20` 为 `-17.50 pp` 协议栈机制（5-bit Short-BSR + 8 HARQ 队列）与 `+6.83 pp` PRNG 方差；`2,048 B` 零堆分配 C99 内核实测 P99 `8.97 / 17.93 µs`（Max `13.61 / 23.33 µs`，`0` 次超 `500 µs`）。
2. **历史两代完整存档（零修改、零覆盖，全部锁保持有效）**：
   - `v7.5 CERT17` + `v7.6`（`12` 锁）：上一代 `HARQSlack_225p_VQ`（`5/5` Holm）与跨帧时序 `\kappa_U1=3` 平台验证；
   - `v7 CERT16` / `v7.1..v7.4`（`301` 锁）：早期 `SlotAligned_v7`（`10/12` Holm）及完整演进档案。

---

## 1. 三分钟一键只读审计、洁净室复现与论文溯源核验

```powershell
# 1) 全链路 326/326 SHA-256 锁定审计（自动级联核验 v4..v7.6 全部 313 锁 + v8 13 锁）
python tools/audit_v8_predvq_cert18.py

# 2) 真·端到端洁净室复现（隔离临时目录编译 v8 ISO C99 核，重跑 16 回合验证 max_dev=0.00e+00 与 C99 逐比特一致）
python tools/verify_cleanroom_v8.py

# 3) 运行 v8 核心闭环单元测试
python -m unittest r20_6g_tsn.tests.test_v8_predvq_closure -v

# 4) 核验 6 页 IEEEtran 正式投稿论文五门禁溯源（326/326 锁、51 锚点、28 组同现绑定、145/145 数值全集、0 工程代号、严格 6 页 PDF）
python tools/verify_paper_numbers.py
```

- **6.00 页 IEEE ICC / GLOBECOM 正式投稿论文**：[`paper/icc_globecom_maintrack/main.tex`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/README.md)。
- **`v8 CERT18` 锁定协议、完整结果与源码**：[`PROTOCOL_V8_CERT18_LOCKED.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/PROTOCOL_V8_CERT18_LOCKED.md) · [`summary_v8_cert18.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) · [`v8_predvq_core.py`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/std_rl/v8_predvq_core.py) · [`predvq_native_kernel_v8.c`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v8.c) · [`indep_nr_tsn_stack_sim_v8.cpp`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v8.cpp)。

---

## 2. 跨代切片角色、未通过项与适用边界透明总账

| 编号 | 切片 / 边界项 | 经 JSON 原件程序化核实的精确事实 | 证据原件 |
|---|---|---|---|
| **`V8-BLIND`** | **`v8 CERT18 [2896..2999]` (`N = 104`) `PredVQ-RL` 处女盲测** | `PredVQ_RL_Adapt` (`0.00%` ovr): `99.94%` SLA (`2/3,120`), `76.39%` Async, `88.81%` 3-Stress; `Holm m=6`: **`5/6` PASS** (`H2..H6 <= 8e-4`, `H1 +4.39 pp p_Holm=0.0602, sign p=3.14e-09`) | [`summary_v8_cert18.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) |
| **`V8-BOUNDS`** | **C++17 外生宽带擦除与屏蔽基线权衡** | C++17 固定 4-CPT `cpp_16ue_bler20_imp` 下无屏障 `PredVQ` (`47.6%`) 低于 `Hard-PLC+RL` (`72.5%`) 与规则 (`50.0%`)，但在 6-CPT `PLC-Heavy` 下反胜 `Hard-PLC+RL` `+20.1 pp` (`95.4% vs 75.3%`)；C++17 EESM 中屏蔽 (`r_min=3,r_stress=5`) `1-Batch B&B` (`72.16%`) 与 `QMIX+Shell` (`64.90%`) 标称 Async 更高但牺牲改写/组合搜索或 `PLC-Heavy/EESM20` SLA (`88.5%/69.2%`) | [`summary_v8_cert18.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) |
| **`V8-DECOMP`** | **跨栈 `EESM-BLER20` 同步同实现方差分解** | `PredVQ`: Python `84.04%` -> C++17 同实现 `66.54%` (**`-17.50 pp` 5-bit Short-BSR + 8-HARQ 机制**) -> C++17 独立 SplitMix64 `73.37%` (**`+6.83 pp` PRNG**)；`Linear-44` 平行呈现 `-18.94 pp` 机制移位 | [`summary_v8_cert18.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) |
| **`PRIOR-SLICES`** | **历史 `v7.5 CERT17` (`5/5`) 与 `v7 CERT16` (`10/12`)** | 分别归属前代 `HARQSlack_225p_VQ` 与 `SlotAligned_v7_Adapt`，在论文 Section IV-A 透明披露，313 锁逐比特保留 | [`summary_v7_5_cert17.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/summary_v7_5_cert17.json) |
