# 外部评审与主会核查指南（`v9.1 PredVQ-RL` `CERT19` + `REP20` + 适配集中式 `Lyap-CPPO-PID` + 无验证泄露独立重训 + RL 归因对照 + 字节守恒 C++17 `v9_2_harqfix` 与 20k 双池自助法 + 全链路 `400/400` SHA-256 锁）

本文件为 IEEE ICC / GLOBECOM 审稿人与独立复现者提供最短核查路径。当前仓库包含严格物理隔离、总计 **`400` 个文件 SHA-256 锁定**（`397` 既有 `v4..v9.1` 历史与主盲/复现/补充对照锁逐比特未动 + **`3` 字节守恒 C++17 `v9_2_harqfix` 与 20,000 次双池独立种子自助法审计锁**）与跨平台 21 命令洁净室原生编译复现及七门禁论文全量溯源审计的闭环证据链：

1. **主方法 `PredVQ-RL`（`v9.1`，`256` 维浮点向量含 `255` 个活跃学习权重 + `1` 个保留槽位、零应用类别 ID、`0.00%` 运行时改写、纯 16-UE 训练零重训外推）的主盲测 `CERT19 [3000..3103]`（`N = 104` 回合 × `10` 种子，`12/12` 锁）与零改动异回合复现 `REP20 [4000..4103]`（`N = 104` 新回合 × `10` 种子，`5/5` 锁）**：
   - **主盲测集 `CERT19` 切片内预注册 `Global Holm-Bonferroni (m = 6, FWER <= 0.05)` `6/6` 通过（事后次要族 `m = 8` 标注非确认性 `8/8` 通过）**：`PredVQ_v9_1_Adapt`（`0.00%` override）达 **`100.00%` 标称 SLA（`0/3,120` 违约；末轮 `FinalIter` 亦 `0/3,120`） / `76.23% [75.51, 76.99]` Async / `68.96%` W-UE / `94.01% [91.19, 96.57]` `3-Stress`（较 `Linear-46` 失败回合削减 `54%`，较前代削减 `23%`） / `91.92%` 零样本 `99%/95%` 紧契约（较前代失败削减 `38%`）**；六项主检验 `H1..H6`（胜 `NoVQ λ=6` `+12.69 pp`、`cfg4` 胜 `StaticClass` `+3.84 pp`、胜 `Hard-PLC+VQ-DPP` `+14.23 pp`、胜 `5s-QMIX+Shell` `+9.09 pp`、胜 `1-Batch B&B` `+2.93 pp`、`PLC-Heavy` 胜 `Hard-PLC+PredVQ` `+3.79 pp`）全部 `p_Holm < 6.00e-4`。
   - **零改动异回合复现集 `REP20` 预注册 `Global Holm-Bonferroni (m = 5, FWER <= 0.05)` `5/5` 通过（全部 `p_Holm < 5.00e-4`）**：完全冻结 `v9.1` 代码与权重，达 **`99.97%` 标称 SLA（`1/3,120`；两盲集合并 208 独立回合共 `1/6,240 = 99.98%`，对比 `Linear-46` `70/6,240` 与 `Lyap-CPPO-PID` `29/6,240`） / `75.99%` Async / `92.60%` `3-Stress` / `93.94%` Tight / `65.97%` `EESM-Nom`**，全面复现对 `NoVQ`（`+13.81 pp`）、`Linear-46`（`+3.90/+7.63 pp`，压力失败削减 `51%`）及前代（`Tight +8.17 pp`、`EESM-Nom +9.02 pp`、`3-Stress +2.31 pp [p=0.0020]`）。
2. **同控制面适配集中式约束强化学习基线 `Lyap-CPPO-PID`（参照 Bi et al., *IEEE TWC* 2021 + Stooke et al., *ICML* 2020，`293` 有效参数，`0.00%` 改写，`9/9` 锁）与 `DEV64` 32 臂单因素 OAT / 跨栈机制拆解（`2/2` 锁）**：
   - 严格在 `TRAIN [0..911]` 以对等 `355.2k` 批预算、双槽 Plackett-Luce 菜单、`VQ-LA`/`CausalTSCAI` 外壳及结算 Freedman 虚拟队列训练（`10/10` 种子达 `100%` 5s 验证 SLA）。对称报告两种检查点：在基线压力表现更强的末轮检查点 **`Lyap FinalIter`**（双盲集 `100.00% (0)/69.23%/88.49%/87.21%` 与 `100.00% (0)/68.84%/86.15%/89.42%`）下，`PredVQ-RL Adapt`（自身两检查点差距 $\le 0.13$ pp）在 `CERT19` 与 `REP20` 上仍削减压力失败 **`48%/47%`（`+5.51/+6.44 pp`）**、紧契约失败 **`37%/43%`（`+4.71/+4.52 pp`）** 并提升标称异步 **`+7.00/+7.15 pp`**；在匹配验证集选模口径（`99.58%/72.20%/81.60%/78.08%` 与 `99.49%/71.46%/77.08%/73.17%`）下，提升 **`+4.02/+4.53 pp` Async（`104/0/0`）**、**`+12.40/+15.51 pp` `3-Stress`（`61/43/0` 与 `73/31/0` 均 `0` 负场，失败削减 `67%/68%`）**、**`+13.85/+20.77 pp` Tight（失败削减 `63%/77%`）**、`cfg4` **`+4.41/+19.71 pp`**、Python/C++17 `EESM-BLER20` **`+33.75..+39.90 pp` / `+36.92..+32.02 pp`**。
   - **同优化器线性/跨批归因消融、10 异种子从零独立重训、16 常数逐个 OAT + Wilks-95% 64 次同时随机 `±20%` 联合扰动与跨栈根因闭合**：`DEV64` 上同 CPPO-PID 优化器与跨批归因将 `Linear-46` 从 CEM 的 `85.31%` 提至 `91.77%` 3-Stress（`91.41%` Tight），而 255w MLP 仍胜 `Linear-46 (CPPO)` `+1.65 pp` Async（`64/0/0, p_boot=0.0302`）与 `+1.93 pp` `EESM-Nom`（`p_boot<1e-4`），以及 `+4.53 pp` `EESM-BLER20`（`p_boot=0.0528, sign_p=4.0e-4`）与 `+1.35 pp` 3-Stress（`p_boot=0.2290, sign_p=2.2e-4`）；单因子去掉跨批归因跌 `-1.24 pp` Async（`p_boot=0.0100`；`FinalIter -1.60 pp`）与 `-1.98 pp` 3-Stress（`p_boot=0.0728, sign_p=0.0414`；`FinalIter -0.42 pp`，同时如实披露 `EESM-BLER20` `79.69% vs. 77.97%`, `p_boot=0.3348, sign_p=0.1796`），同时去掉生存塑形则 SLA 降至 `98.75%`、3-Stress 跌 `-5.52 pp`（`p_boot=2e-4`）。10 个不相交新种子（`101..1010`，打乱训练回合顺序）从零独立重训 `10/10` 达 `100%` 验证 SLA，在 `DEV64` 复现 `99.74%/76.18%/92.55%/91.25%/67.62%/78.59%`（与冻结种子差 `[-0.57, +0.62] pp`, `p_boot>=0.2038`；C++17 `100.0%/71.25%` 标称，`EESM-BLER20` `74.69%/75.94%` vs 冻结 `76.41%`）。32 臂单因素 OAT 扰动最大偏移仅 `0.00/0.15/0.47/2.97/0.28/2.50 pp`，64 次 16 常数同时 `±20%` 随机扰动（`96.25%` Wilks P95 覆盖；前 16 次最大 `0.00/0.13/0.52/3.12/0.36/2.50 pp`）P95 与最大偏移仅 `0.00/0.17/0.57/2.34/0.38/1.56 pp` 与 `0.00/0.21/0.68/3.12/0.49/2.50 pp`（全 6 指标对 CEM `Linear-46` 与 `Lyap` 两检查点保持 `32/32` OAT 与 `64/64`［`16/16`］联合全正增益，对同优化器 CPPO `Linear-46` 5/6 指标 `64/64` 正增益［Tight `32/64`］；对未发表内部前代 `Predecessor` 在 SLA/3-Stress/Tight/`EESM-Nom` 四项保持 `32/32` 与 `64/64` 正增益，而在标称异步与 Python `EESM-BLER20` 两项为 `0/32` 与 `0/64`）；6 类策略×48 快照 C++17 **`0/288` 零失配**，同步因子实验将 Python->C++17 `EESM-BLER20` 机制差（`PredVQ-RL -7.81 pp` vs. `Predecessor -13.75 pp`）拆解为非 MCS 表协议栈机制（如无死区快响应 `VQ-LA` EWMA 与 8-HARQ 账本，`-22.50` vs. `-32.35 pp`）与更低 SINR（更不保守）的 `NR_MCS_TAB1` 16-QAM 门限（`+14.69` vs. `+18.60 pp`），`PredVQ-RL` 相对多因子前代将协议栈退避损失缩减 **`+9.85 pp`**（单因子 `NoLAObs` 占 `+4.33 pp`），解释排名反转；11×6（5 基线 11×5）边界台账（针对非前代/非 B&B 对照基线，不含 `Predecessor` 与 `1-Batch B&B`，`+1 pp` SLA / `+0.25 pp` Async 容差）在预注册 `>=95%` SLA 口径为 `64/66`（5 基线 `54/55`）未输，在**非退化 SLA `[>= ref - 0.10 pp]` 开发后诊断台账**下保持 **`0/66`（`0/55`）诊断性失利**；`2,160 B` 静态上下文零堆分配 ISO C99 核实测 `16/32 UE P99 = 9.86 / 20.02 µs`（`0` 超 `500 µs`）。
3. **历史三代完整存档（零修改、零覆盖，全部锁保持有效）**：
   - `v8 CERT18`（`13` 锁，前代 246p `5/6` Holm `H1 p=0.0602`）、`v7.5 CERT17` + `v7.6`（`12` 锁，`5/5` Holm）、`v7 CERT16` / `v7.1..v7.4`（`301` 锁，`10/12` Holm）。

---

## 1. 三分钟一键只读审计、洁净室复现与论文溯源核验

> **首次从 GitHub 克隆说明**：七份大型 `v9/v9.1` 明细 JSON（`21–104 MB`）在仓库中以逐比特无损 `.json.gz` 存档；`tools/audit_v9_1_*.py` 已内置**自动无损还原**逻辑。从 GitHub 全新克隆后运行步骤 1 会自动还原全部 7 份明细并校验 `v9.1` 独立锁定链（完整 `400/400` 历史级联需在包含本地 `v4..v5.2` 早期产物的完整工作区中运行；外部评审亦可直接使用步骤 5 生成的匿名洁净室包 `dist/anonymous_predvq_rl_icc_globecom.zip` 完成全部 `21` 条命令复现）。

```powershell
# 0) 可选（步骤 1 亦会自动执行）：无损还原 7 份 SHA-256 锁定明细 JSON
python -c "import gzip, pathlib, shutil; [shutil.copyfileobj(gzip.open(p,'rb'), p.with_suffix('').open('wb')) for p in pathlib.Path('r20_6g_tsn/artifacts').glob('v9*/*_details.json.gz') if not p.with_suffix('').exists()]"

# 1) 全链路 400/400 SHA-256 锁定审计（级联核验 v4..v9.1 全部 397 既有锁 + 字节守恒 C++17 与双池自助法 3 锁）
python tools/audit_v9_1_cert19.py
python tools/audit_v9_1_rep20.py
python tools/audit_v9_1_ext_lyap_cppo.py
python tools/audit_v9_1_dev64_diag.py
python tools/audit_v9_1_dev64_rl_attrib.py
python tools/audit_v9_1_dev64_indep_retrain.py
python tools/audit_v9_1_blind_indep_retrain.py
python tools/audit_v9_1_blind_supp_controls.py
python tools/audit_v9_1_harqfix_stats.py

# 2) 真·端到端洁净室复现（在隔离临时目录从源码鲜活编译 2,160 B ISO C99 核与独立 C++17 协议栈，重跑 16 盲测回合验证 max_dev=0.00e+00 与 C99 逐比特一致；亦支持 --no-compiler 纯 Python 回退）
python tools/verify_cleanroom_v9_1_cert19.py

# 3) 运行 v9.1、Lyap-CPPO-PID、同优化器/跨批归因、独立重训、盲测补充对照与 v9.2 HARQ 字节守恒核心单元测试
python r20_6g_tsn/tests/test_v9_1_predvq_dev.py
python r20_6g_tsn/tests/test_v9_1_ext_lyap_cppo.py
python r20_6g_tsn/tests/test_v9_1_dev64_rl_attrib.py
python r20_6g_tsn/tests/test_v9_1_dev64_indep_retrain.py
python r20_6g_tsn/tests/test_v9_1_blind_indep_retrain.py
python r20_6g_tsn/tests/test_v9_1_blind_supp_controls.py
python r20_6g_tsn/tests/test_v9_2_harq_byte_conservation.py

# 4) 核验 6 页 IEEEtran 正式投稿论文七门禁溯源（400/400 锁、主表三区加粗/下划线、全量数值溯源、PDF 1.4 字体全嵌入、0 禁词、严格 6 页 PDF）
python tools/verify_paper_numbers.py
python tools/verify_paper_numbers_v9_1.py

# 5) 一键构建、PDF 压缩流深度脱敏扫描并在隔离临时空目录实跑全部 21 条验证命令（含 C99/C++17 原生编译与 --no-compiler 回退）的匿名评审代码包（输出 dist/anonymous_predvq_rl_icc_globecom.zip，leaks=0）
python tools/build_anonymous_artifact.py
```

- **6.00 页 IEEE ICC / GLOBECOM 正式投稿论文**：[`paper/icc_globecom_maintrack/main.tex`](paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](paper/icc_globecom_maintrack/README.md)。
- **`v9.1` 核心锁定协议、完整结果与源码**：[`PROTOCOL_CERT19_LOCKED.md`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/PROTOCOL_CERT19_LOCKED.md) · [`REPORT_V9_1_CERT19_FINAL.md`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`summary_v9_1_cert19.json`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) · [`PROTOCOL_REP20_LOCKED.md`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/PROTOCOL_REP20_LOCKED.md) · [`summary_v9_1_rep20.json`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) · [`PROTOCOL_EXT_LYAP_CPPO_LOCKED.md`](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/PROTOCOL_EXT_LYAP_CPPO_LOCKED.md) · [`summary_v9_1_ext_lyap_cppo_blind.json`](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) · [`v9_1_predvq_core.py`](r20_6g_tsn/std_rl/v9_1_predvq_core.py) · [`v9_1_ext_lyap_cppo.py`](r20_6g_tsn/std_rl/v9_1_ext_lyap_cppo.py) · [`predvq_native_kernel_v9.c`](r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c) · [`indep_nr_tsn_stack_sim_v9_1_ext.cpp`](r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1_ext.cpp)。

---

## 2. 跨代切片角色与适用边界透明总账

| 编号 | 切片 / 边界项 | 经 JSON 原件程序化核实的精确事实 | 证据原件 |
|---|---|---|---|
| **`V91-BLIND`** | **`v9.1 CERT19 [3000..3103]` (`N = 104`) 主盲测** | `PredVQ_v9_1_Adapt` (`0.00%` ovr): `100.00%` SLA (`0/3,120`), `76.23%` Async, `94.01%` 3-Stress, `91.92%` Tight `99/95`; `Holm m=6`: **`6/6` PASS** (`H1..H6 < 6.0e-4`) | [`summary_v9_1_cert19.json`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) |
| **`V91-REP20`** | **`v9.1 REP20 [4000..4103]` (`N = 104`) 零改动异回合复现** | 冻结权重零修改：`99.97%` SLA (`1/3,120`; 合并 `1/6,240`), `75.99%` Async, `92.60%` 3-Stress, `93.94%` Tight, `65.97%` `EESM-Nom`; `Holm m=5`: **`5/5` PASS** (`< 5.0e-4`) | [`summary_v9_1_rep20.json`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) |
| **`V91-EXT-RL`** | **同控制面适配集中式约束 RL 基线 `Lyap-CPPO-PID` (`293p`)** | `0.00%` ovr，`10/10` 种子 `100%` 5s 验证收敛：较其更强末轮 `FinalIter`，`PredVQ-RL` 在双盲集削减压力失败 `48%/47%`（`+5.51/+6.44 pp`）、提升异步 `+7.00/+7.15 pp`；同规则选模口径削减压力失败 `67%/68%`（`+12.40/+15.51 pp`，`61/43/0` 与 `73/31/0` 零负场）、提升异步 `+4.02/+4.53 pp`；`0/288`（6 臂×48 快照）C++17 零失配 | [`summary_v9_1_ext_lyap_cppo_blind.json`](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) |
| **`V91-BLIND-SUPP`** | **双盲集只读 RL 归因对照、无验证泄露重训与 20k 双池自助法（`Non-Confirmatory`）** | `1-Batch Non-Causal Ref.` 短视 2 槽特权参考（1 种子 312 rollout，非物理上界）`90.54%/90.70%` Async；零 RL 精确 `PredVQ+1B B&B`（`TRAIN[0..15]` 2 标量）落后 `+2.75/+2.73 pp` Async、`+10.99/+10.54 pp` 3-Stress（失败削减 `65%/59%`, $p_{\mathrm{boot}}<10^{-4}$）；负对照 `PredVQ+2B` 跌至 `78.53%/77.24%`；`3-Batch RHC-LP` 落后 `22+ pp` Async；`CPPO Lin-46 BestVal` 达 `203/208=97.60%` 达标（双侧 CP `94.48%`、单侧 `95.01% >= 95%`，`FinalIter 97.35%`）但压力跨种子 SD 高 3 倍（`2.05/2.58` & `1.65/2.23` vs 冻结 MLP `0.66/0.86 pp`）；10 异种子重训以无验证泄露 `FinalIter` 锚定（`99.94%` SLA / `95.84%` CP / `93.11%/91.38%` 3-Stress / `0/96` 零失配），20k 双池独立种子自助法下对 `CPPO Lin-46` 的 Async/Stress 不显著（$p_{\mathrm{2p}}\ge 0.071$），稳健优势集中于 **EESM-Nom（`+1.45/+1.74`, `+1.83/+1.94 pp`, $p_{\mathrm{2p}}\le 0.0019$）**、**EESM20（`+4.33/+5.29 pp` vs BestVal, $p_{\mathrm{2p}}\le 0.0247$）** 与 `3×` 更低压力 SD | [`summary_v9_1_blind_supp_controls.json`](r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json) · [`summary_v9_1_blind_indep_retrain.json`](r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json) · [`summary_v9_1_harqfix_and_stats.json`](r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json) |
| **`V91-HARQFIX`** | **字节守恒 C++17 修复审计 `v9_2_harqfix` 与诚实反例（`3/3` 新锁）** | 修复旧版 C++17 部分重传 NACK 覆写余留段缺陷（原版主盲集 `83,018` 次触发丢 `32.5 MB`，Python `deque` 本身严格守恒）；修复后 100% 回合 `0 B` 丢失、`0` 字节不守恒、`0/384`（8 策略×48 快照）零失配：`Exog. BLER20` 升至 `93.2%`（对 `Hard-PLC+RL` `94.0%` 仅差 `-0.9 pp`，后者 `6-CPT` 跌至 `78.7%`）、`EESM-BLER20` 升至 `90.5%`（前代 `92.9%` 异步低 `-4.68 pp`，与 Python 同号，撤回旧版伪反转）、双盲集同步 Python→C++17 跨栈差均收至 **`-2.31 pp`**；如实披露窄反例：`Abund.-BW 32 UE` `Hard-PLC+RL` 异步略胜 `+0.03/+0.11 pp`，修复 C++17 `32-UE Tight-6` 上 `Lyap Val-Sel` `74.28%` 略胜 `PredVQ` `73.26%`（`Lyap FinalIter 70.68%`） | [`indep_nr_tsn_stack_sim_v9_2_harqfix.cpp`](r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_2_harqfix.cpp) · [`summary_v9_1_harqfix_and_stats.json`](r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json) · [`test_v9_2_harq_byte_conservation.py`](r20_6g_tsn/tests/test_v9_2_harq_byte_conservation.py) |
| **`V91-DECOMP`** | **跨栈 `EESM-BLER20` 双因子机制定位、同优化器 RL/归因消融、10 异种子从零独立重训与 16 常数 OAT/Wilks-64 联合敏感性** | 盲测同步轨迹机制差 `-7.98 pp`（PRNG `+5.19 pp`）；`DEV64` 同步因子实验拆解为非 MCS 表协议栈机制（`-22.50` vs. 前代 `-32.35 pp`）与 `NR_MCS_TAB1` 16-QAM 门限（`+14.69` vs. `+18.60 pp`），相对多因子前代缩减退避损失 `+9.85 pp`（单因子 `NoLAObs` 占 `+4.33 pp`）；同 CPPO-PID 下 255w MLP 胜 `Linear-46` `+1.65/+1.93 pp` Async/`EESM-Nom`，单因子去跨批归因跌 `-1.24 pp` Async / `-1.98 pp` 3-Stress（`EESM-BLER20` `79.69% vs. 77.97%`, `p_boot=0.3348`）；10 异种子（`101..1010`）乱序从零重训与冻结种子差 `[-0.57, +0.62] pp`（`p_boot>=0.2038`，C++17 `74.69%/75.94%` vs 冻结 `76.41%`）；32 臂 OAT 与 Wilks-95% 64 次 16 常数同时 `±20%` 随机扰动 P95/最大偏移 `0.00/0.17/0.57/2.34/0.38/1.56 pp` 与 `0.00/0.21/0.68/3.12/0.49/2.50 pp` | [`summary_v9_1_dev64_oat_cpp_diag.json`](r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json) · [`summary_v9_1_dev64_rl_attrib_joint_sens.json`](r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json) · [`summary_v9_1_dev64_indep_retrain_joint64.json`](r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json) |
| **`PRIOR-SLICES`** | **历史 `v8 CERT18` (`5/6`)、`v7.5 CERT17` (`5/5`) 与 `v7 CERT16` (`10/12`)** | 分别归属前代方法，在论文 Section IV-A 全量透明披露，351 个既有锁逐比特保留 | [`summary_v8_cert18.json`](r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json) |
