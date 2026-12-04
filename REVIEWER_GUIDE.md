# 外部评审与主会核查指南（`CERT16` 唯一主盲测锚定 + `v7.1..v7.3.1` 全链路 `291/291` SHA-256 锁）

本文件为 IEEE ICC / GLOBECOM 审稿人与独立复现者提供最短核查路径。当前仓库包含严格物理隔离、总计 **`291` 个文件 SHA-256 锁定**（`189` 早期锁 + `19` `v7 DEV` + `19` `v7 CERT16` + `14` `v7.1` + `19` `v7.2` + `19` `v7.3` + `12` `v7.3.1`）且无任何新切片膨胀的完整证据链：

1. **唯一主盲测确认基准 `v7 (OARC-v5) CERT16 [2768..2831]`（Sole Primary Blind Benchmark）**：单次空目录零缓存执行，`19/19` 锁，自生成后零字节修改；`Op1..Op4 = 4/4 True`，`Global Holm m=12: 10/12`，`ALL_V7_CONFIRMATORY_PASS = False` 原样披露（`C02 vs LinearIdx +1.01 pp, Holm=0.0630`；`C08 vs FixedR3 +1.09 pp, p=0.3605`）。
2. **跨信道模型移位复现包 `v7.1`（`DEV_HELD64 [1200..1263]`，`14/14` 锁）**：独立参数化 6 子带 EESM + LDPC BG2 码块分段移位验证，`Holm m=3: 2/3`（`ALL=False` 原样披露 `H3 p=0.9368`）。
3. **历史封板与勘误对账存档 `v7.2`（`HELD_CONF64 [1300..1363]`，`19/19` 锁）**：零回退 VQ 首轮封板，两项工程勘误已在 `v7.3` 透明对账闭合。
4. **外部多智能体/混合 CG 与 C99 收口包 `v7.3`（`CONF_CLEAN64 [1400..1463]`，`19/19` 锁）**：`10-vs-10` 种子 `Holm m=4: 4/4 True`，`225p/909p` 零堆分配 C99 内核 `0 / 12,240` 超 `500 µs`，零常量双档案选择器。
5. **零新切片审稿红队终极闭合补丁 `v7.3.1`（复用固定切片 `CONF_CLEAN64` & `HELD_CONF64`，`12/12` 新锁，协议加锁后 **`0` 代码修改**）**：
   - 闭合 `S0-1`：真正激活完整 `OARC-v5` 外壳（`r_min=3 -> r_stress=5` 屏障 + `CausalTSCAI v2` + `OARC-LA-VQ`）的 `LGQP_QMIX_2Tier_FullOARCShell`（将 QMIX All-Met 从 `94.58%` 拉升至 **`99.64%`**、`EESM-OLLA` 从 `16.88%` 拉升至 **`99.22%`**，但需 **`19.11%` 批次改写［高出主臂 `73×`］**，且主臂 AET 仍显著胜其 **`+6.00 pp [+4.81, +7.19]`，`64/0/0, p < 1e-4`**）；
   - 闭合 `S1-5`：`10` 种子 **`2x` 训练预算（`1,920` `TRAIN` 轮/种子 + 完整 `5s` 验证 + 12 点学习曲线）** `LGQP_QMIX_2Tier_2xBudget`（无屏障 All-Met 升至 `98.75%`、完整外壳 `99.95%`，AET 收敛平台为 `67.78% / 67.45%`；`960` 轮主臂以一半预算仍显著胜其 **`+5.93 pp / +6.26 pp`**）；
   - 闭合 `S0-2`：修复独立 C++17 外生 `20%` 脉冲误码下 `target_bler=0.10` OLLA+LA 积分饱和与 `max(X,0.20)` `26.7%` 失真（[`indep_nr_tsn_stack_sim_v73_1.cpp`](r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v73_1.cpp)，全 `11` 类策略 `0 / 528` 授权失配），`CONF_CLEAN64` 上主臂 C++17 `cpp_16ue_bler20_imp` 达 **`79.69%`**（与 Python **`79.84%`** 仅差 **`0.16 pp`**！），彻底消除图文数字矛盾。

---

## 1. 三分钟一键只读审计与端到端洁净室源码复现

```powershell
# 1) 只读审计全部五套锁定包（279 既有锁 + 12 v7.3.1 锁 = 291/291 SHA-256 锁，0 协议后修改，0 跨语言授权失配）
python tools/audit_v7_cert16.py
python tools/audit_v7_1_maintrack.py
python tools/audit_v7_2_final.py
python tools/audit_v7_3_final.py
python tools/audit_v7_3_1_final.py

# 2) 真·端到端洁净室从源码编译 + 鲜活仿真复现（隔离临时目录剔除预编译 .dll/.so/.exe 与 v4..v6 缓存，
#    从源码编译 C99 与 C++17 v7.3/v7.3.1，核验 11 臂 0 授权失配，鲜活重跑 Python FullOARCShell + 64 回合 C++17 nom & bler20_imp 断言 0.00000 偏差）
python tools/verify_cleanroom_v7_3_1.py

# 3) 运行 v7..v7.3.1 全部 26 项核心单元测试
python -m unittest r20_6g_tsn/tests/test_v7_audit_closure.py r20_6g_tsn/tests/test_v7_1_maintrack_closure.py r20_6g_tsn/tests/test_v7_2_final_closure.py r20_6g_tsn/tests/test_v7_3_surgical_closure.py r20_6g_tsn/tests/test_v7_3_1_postclosure_patch.py -v
```

- **`CERT16` 主基准锚定图表与单切片无常量总表**：[`docs/figures_v7_3_1_final/README.md`](docs/figures_v7_3_1_final/README.md) · [`TABLES_V7_3_1_CERT16_ANCHORED_FINAL.md`](docs/figures_v7_3_1_final/TABLES_V7_3_1_CERT16_ANCHORED_FINAL.md) · [`REPORT_V7_3_1_POSTCLOSURE_PATCH.md`](r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205/REPORT_V7_3_1_POSTCLOSURE_PATCH.md)。

---

## 2. 全部确认族、负面结果与适用边界透明总账

| 编号 | 角色 / 边界 / 勘误项 | 经 JSON 原件程序化核实的精确结论 | 证据原件 |
|---|---|---|---|
| **`PRIMARY`** | **`v7 CERT16 [2768..2831]` 唯一主盲测基准**（`Global Holm m=12: 10/12`, `ALL=False`） | `Op1..Op4 = 4/4 True`（`100%` Nom & Raw, `0.21%` Ovr, `74.20%` AET）；公开披露 `C02 vs LinearIdx`（`+1.01 pp, Holm=0.0630`）与 `C08 vs FixedR3`（`+1.09 pp, p=0.3605`） | `summary_v7_cert.json` |
| **`REP-1`** | `v7.1 DEV_HELD64 [1200..1263]` 独立 EESM 移位（`Holm m=3: 2/3`, `ALL=False`） | `H1`（vs `NoVQ6` `+4.33 pp` AET / `+40.00 pp` Raw）与 `H2` 通过；`H3` `eesm_nom_raw` `99.38% vs 99.22%`（`p=0.9368`） | `summary_v7_1.json` |
| **`REP-2`** | `v7.2 HELD_CONF64 [1300..1363]` 历史封板与对账（`Holm m=4: 4/4`） | 公开披露并修复选择器 Python P99 误查与 C++17 `DeepMLP`/`CG` 步长排序漏植；`v7.3.1` 进一步对齐 C++17 `BLER20-Imp`（`76.72%` vs Python `80.78%`） | `summary_v7_3_1.json` |
| **`REP-3`** | `v7.3 + v7.3.1 CONF_CLEAN64 [1400..1463]` 外部基线与跨栈复现（零新切片，`0` 锁后修改） | `10-vs-10` 胜 `NoVQ6 (+5.27 pp)`、胜 `QMIX 1x/2x FullOARCShell (+6.00 / +6.26 pp)`、标称胜 `Becker2025 (+9.94 pp)`、C++17 胜 `NoVQ6 (+5.93 pp)`；C++17 `BLER20-Imp` **`79.69%` vs Python `79.84%`** | `REPORT_V7_3_1_POSTCLOSURE_PATCH.md` |
| **`SCOPE-1`** | `Shield` 不可行性、`Becker2025` 标称边界与 `909p DeepMLP` 跨骨干定位 | `Shield` 改写率 `11.44%` 违背 `<=1.0%` 自治约束 `11×`；`Becker2025` 仅对比标称静态+动态混合；`909p DeepMLP`（`4.00%` 改写）证明 VQ 跨骨干普适性（`+8.68/+8.13 pp`） | `REPORT_V7_3_1_POSTCLOSURE_PATCH.md` §3 |
