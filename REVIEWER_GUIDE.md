# 外部评审与主会核查指南（`v9.1 PredVQ-RL` `CERT19` 盲测 + `DEV64` 红队加固 + 全链路 `365/365` SHA-256 锁）

本文件为 IEEE ICC / GLOBECOM 审稿人与独立复现者提供最短核查路径。当前仓库包含严格物理隔离、总计 **`365` 个文件 SHA-256 锁定**（`351` 既有 `v4..v9.1-dev` 历史锁 + **`12` `v9.1 CERT19` 锁** + **`2` `DEV64` 红队敏感性/`2×2` 归因加固锁**）与端到端洁净室复现以及统一双脚本五门禁论文溯源审计的闭环证据链：

1. **最新主方法 `PredVQ-RL`（`v9.1`，`256` 维浮点向量含 `255` 个活跃学习权重 + `1` 个保留槽位、零应用类别 ID、`0.00%` 运行时改写、纯 16-UE 训练零重训外推）的独立盲测 `CERT19 [3000..3103]`（`N = 104` 回合 × `10` 种子，`12/12` 新锁）与 `DEV64` 同切片红队加固（`2/2` 锁）**：
   - **切片内预注册 `Global Holm-Bonferroni (m = 6, FWER <= 0.05)` `6/6` 通过（`ALL = True`；事后次要族 `m = 8` 非确认性 `8/8` 通过）**：执行前加密锁定 `PROTOCOL_CERT19_LOCKED.md`（SHA-256 `2bb2bc3a0cf44897...`）并完成隔离 `--dry-run-smoke`，零锁后修改。均衡自治运行点 `PredVQ_v9_1_Adapt`（`0.00%` override）达 **`100.00%` 标称 SLA（`0/3,120` 违约；末轮 `FinalIter` 亦 `0/3,120`） / `76.23% [75.51, 76.99]` Async / `68.96%` W-UE / `94.01% [91.19, 96.57]` `3-Stress`（较 `Linear-46` 失败回合削减 `54%`，较前代 `v8` 削减 `23%`） / `91.92%` 零样本 `99%/95%` 紧契约（较 `v8` 失败回合削减 `38%`）**：
     - `H1`（vs 同池无屏障 `NoVQ λ=6` `3-Stress`）：**`+12.69 pp [+4.84, +23.27]`**，`p_Holm < 6.00e-4`（`84/18/2`, sign `p = 9.67e-23`；较前代切片 `+4.39 pp` 的 `+8.30 pp` 增幅 = **`+1.79 pp` 同切片 `v9.1 vs v8` 方法真增益** + `+3.40 pp` 切片漂移 + `-3.11 pp` `NoVQ` 漂移）— **PASS**；
     - `H2`（连续非对齐 `cfg4` vs `StaticClass_CPT_Only` Async）：**`+3.84 pp [+2.55, +5.09]`**，`p_Holm < 6.00e-4`（`104/0/0`，`BLER20 +17.88 pp`）— **PASS**；
     - `H3`（vs `Hard-PLC+VQ-DPP` Async）：**`+14.23 pp [+13.57, +14.90]`**，`p_Holm < 6.00e-4`（`104/0/0`）— **PASS**；
     - `H4`（vs `5s-QMIX+Shell`, `12.35%` 改写）：**`+9.09 pp [+8.08, +10.35]`**，`p_Holm < 6.00e-4`（`104/0/0`）— **PASS**；
     - `H5`（vs `1-Batch B&B` Async）：**`+2.93 pp [+2.41, +3.46]`**，`p_Holm < 6.00e-4`（`103/0/1`）— **PASS**；
     - `H6`（`PLC-Heavy` vs `Hard-PLC+PredVQ` Async）：**`+3.79 pp [+2.79, +5.01]`**，`p_Holm < 6.00e-4`（`104/0/0`，SLA `+17.1 pp`：`99.8% vs 82.7%`）— **PASS**。
   - **五臂预注册盲测组件消融与跨栈方差分解**：独立证实无显著部署期 $V_t$ 依赖（`NoUnmaskVt` / `FixedVmax`），三条风险通道（`s_la_cell`、`s_bud`、抗饱和 `cusum_max=5.15`）各自正交贡献；C++17 `0/240` 快照失配、`7/7` 胜 `v8`/`Linear-46`/`NoVQ6`，`EESM-BLER20` 达 `81.8%`（11 臂 SLA 第 1），同步轨迹分解机制差收窄至 `-7.98 pp`（PRNG `+5.19 pp`）；`2,160 B` 零堆分配 ISO C99 核实测 P99 `9.86 / 20.02 µs`（Max `12.84 / 27.46 µs`，`0` 超 `500 µs`）。
2. **历史三代完整存档（零修改、零覆盖，全部锁保持有效）**：
   - `v8 CERT18`（`13` 锁，前代 246p `5/6` Holm `H1 p=0.0602`）、`v7.5 CERT17` + `v7.6`（`12` 锁，`5/5` Holm）、`v7 CERT16` / `v7.1..v7.4`（`301` 锁，`10/12` Holm）。

---

## 1. 三分钟一键只读审计、洁净室复现与论文溯源核验

> **首次从 GitHub 克隆后的大文件还原说明**：由于三份全量明细 JSON（`82–104 MB`）超过/逼近 GitHub 单文件 `100 MB` 限制，仓库中以逐比特无损 `.json.gz` 形式存档；首次克隆后先执行第 0 步无损解压，即可与本地 `363/363` SHA-256 锁逐比特一致。

```powershell
# 0) 仅首次从 GitHub 克隆时需要：无损还原 3 份 SHA-256 锁定明细 JSON（本地已有则自动跳过）
python -c "import gzip, pathlib, shutil; [shutil.copyfileobj(gzip.open(p,'rb'), p.with_suffix('').open('wb')) for p in pathlib.Path('r20_6g_tsn/artifacts').glob('v9*/v9*_full_details.json.gz') if not p.with_suffix('').exists()]"

# 1) 全链路 363/363 SHA-256 锁定审计（级联核验 v4..v9.1-dev 全部 351 锁 + CERT19 12 锁）
python tools/audit_v9_1_cert19.py

# 2) 真·端到端洁净室复现（隔离临时目录编译 v9.1 ISO C99 核，重跑 16 回合验证 max_dev=0.00e+00 与 C99 逐比特一致）
python tools/verify_cleanroom_v9_1_cert19.py

# 3) 运行 v9.1 核心单元测试
pytest r20_6g_tsn/tests/test_v9_1_predvq_dev.py -v

# 4) 核验 6 页 IEEEtran 正式投稿论文六门禁溯源（365/365 锁、列/行严格最优加粗核验、全量数值溯源、0 禁词、严格 6 页 PDF）
python tools/verify_paper_numbers.py
python tools/verify_paper_numbers_v9_1.py

# 5) 一键构建、PDF 压缩流深度脱敏扫描并自动在临时空目录实跑全部 6 个验证脚本的匿名评审代码包（输出 dist/anonymous_predvq_rl_icc_globecom.zip，纯 Python 无编译器环境与 Linux gcc/g++ 环境双端开箱通过）
python tools/build_anonymous_artifact.py
```

- **6.00 页 IEEE ICC / GLOBECOM 正式投稿论文**：[`paper/icc_globecom_maintrack/main.tex`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/README.md)。
- **`v9.1 CERT19` 锁定协议、完整结果与源码**：[`PROTOCOL_CERT19_LOCKED.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/PROTOCOL_CERT19_LOCKED.md) · [`REPORT_V9_1_CERT19_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`summary_v9_1_cert19.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) · [`v9_1_predvq_core.py`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/std_rl/v9_1_predvq_core.py) · [`predvq_native_kernel_v9.c`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c) · [`indep_nr_tsn_stack_sim_v9_1.cpp`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp)。

---

## 2. 跨代切片角色与适用边界透明总账

| 编号 | 切片 / 边界项 | 经 JSON 原件程序化核实的精确事实 | 证据原件 |
|---|---|---|---|
| **`V91-BLIND`** | **`v9.1 CERT19 [3000..3103]` (`N = 104`) `PredVQ-RL` 盲测** | `PredVQ_v9_1_Adapt` (`0.00%` ovr): `100.00%` SLA (`0/3,120`), `76.23%` Async, `94.01%` 3-Stress, `91.92%` Tight `99/95`; `Holm m=6`: **`6/6` PASS** (`H1..H6 < 6.0e-4`) | [`summary_v9_1_cert19.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) |
| **`V91-BOUNDS`** | **C++17 `1-Batch B&B` 时延、外生擦除与放松边界台账** | 原生 C++17 屏蔽 `1-Batch B&B` 耗时 `2.10–3.53 µs` P50 (`11.29–100.66 µs` Max) 且在 C++17 标称/OLLA/PLC-Heavy/EESM20 异步更高，但 SLA 落后（`PLC-Heavy 96.2 vs 97.1%`, `Exog 44.2 vs 64.6%`, `EESM20 74.0 vs 81.8%`）且 Python 全面落后；C++17 `Exog. BLER20` `64.6%` 低于 `Hard-PLC+RL` (`81.5%`)，而 `PLC-Heavy` 反胜 `+19.4 pp` (`97.1% vs 77.7%`)；Python 11 场景严格帕累托 `0/55` 失地，放松 `>=95%` 口径仅 `scale_24ue` 对违约 `Linear-46 (99.7%)` 差 `-0.44 pp` | [`summary_v9_1_cert19.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) |
| **`V91-DECOMP`** | **跨栈 `EESM-BLER20` 同步同实现方差分解** | `PredVQ_v9_1`: Python `84.62%` -> C++17 同实现 `76.63%` (**`-7.98 pp` 5-bit Short-BSR + 8-HARQ 机制**，较 `v8 -12.60 pp` 收窄超 1/3) -> C++17 独立 SplitMix64 `81.83%` (**`+5.19 pp` PRNG**) | [`summary_v9_1_cert19.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) |
| **`PRIOR-SLICES`** | **历史 `v8 CERT18` (`5/6`)、`v7.5 CERT17` (`5/5`) 与 `v7 CERT16` (`10/12`)** | 分别归属前代方法，在论文 Section IV-A 全量透明披露，351 个既有锁逐比特保留 | [`summary_v8_cert18.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) |
