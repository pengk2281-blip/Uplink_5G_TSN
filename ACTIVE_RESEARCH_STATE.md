# 当前研究状态

<!-- one_screen_progress:start -->
> **更新于 2026-12-10（唯一活跃真相页；`v4..v9.1` 逐轮完整过程记录已原样归档至 [`docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md`](docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md)，按版本交付入口见 [`CURRENT_DELIVERY.md`](CURRENT_DELIVERY.md)）**

## 1. 当前冻结主线与核心交付（`v9.1 PredVQ-RL`）

- **主方法**：`PredVQ-RL`（`v9.1`，`256` 维浮点向量含 `255` 个活跃学习权重 + `1` 个保留槽位、零应用类别 ID [`contract-only`]、`0.00%` 运行时改写、纯 16-UE 训练零重训外推至 20–32 UE、`2,160 B` 静态上下文零堆分配 ISO C99 内核实测 `16/32 UE P99 = 9.86 / 20.02 µs`）。
- **论文终稿（6.00 页 IEEE ICC / GLOBECOM 主会 `IEEEtran`）**：[`paper/icc_globecom_maintrack/main.tex`](paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](paper/icc_globecom_maintrack/README.md)。`\doubleblindtrue` 与 `\doubleblindfalse` 双模式均编译为精确 **6.00 页 US Letter PDF 1.4、`0` `Overfull \hbox`、`0` `Underfull \hbox (badness 10000)`、100% 字体嵌入**。
- **全链路核验与匿名复现包**：
  - 密码学锁：**`397/397` SHA-256 锁**全过（`351` 历史锁 + `12` `CERT19` + `2` `DEV64` 加固 + `5` `REP20` + `9` `Lyap-CPPO-PID` + `2` `DEV64` OAT/跨栈 + `3` `DEV64` 同优化器/跨批归因 + `3` `DEV64` 独立重训/Wilks-64 + `5` 双盲集独立重训 + `5` 双盲集 RL 必要性补充对照）。
  - 论文七门禁溯源：[`tools/verify_paper_numbers.py`](tools/verify_paper_numbers.py) 与 [`tools/verify_paper_numbers_v9_1.py`](tools/verify_paper_numbers_v9_1.py) 全过。
  - 双盲洁净室包：[`tools/build_anonymous_artifact.py`](tools/build_anonymous_artifact.py) -> `dist/anonymous_predvq_rl_icc_globecom.zip`（`3.94 MiB`，隔离临时目录实跑 **`19/19` 命令全过**，含 C99/C++17 原生编译与 `--no-compiler` 回退，`leaks=0`）。
  - 外部评审一键核查路径见 [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md)，论文完整数值与边界摘要见 [`PAPER_STATUS.md`](PAPER_STATUS.md)。

## 2. 证据认识论分层总表（严禁跨层混读）

| 层级 | 切片 / 实验包 | 核心实证结果（均经 JSON 原件核实） | 主入口 |
| :--- | :--- | :--- | :--- |
| **主确证盲测** | `CERT19 [3000..3103]`（`N=104`, `10` 种子，`12/12` 锁） | `PredVQ-RL Adapt`（`0.00%` ovr）：`100.00%` SLA（`0/3,120`, 95% CP 下界 `96.52%`）、`76.23%` Async、`94.01%` 3-Stress、`91.92%` Tight；预注册 **`Global Holm m=6: 6/6 PASS`**（`p_Holm < 6.0e-4`）；`0/288`（6 臂×48 快照）C++17 零失配 | [`REPORT_V9_1_CERT19_FINAL.md`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`summary_v9_1_cert19.json`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) |
| **零改动异回合复现** | `REP20 [4000..4103]`（`N=104`, `10` 种子，`5/5` 锁） | 冻结权重零改动：`99.97%` SLA（`1/3,120`；两盲集合并 `1/6,240 = 99.98%`）、`75.99%` Async、`92.60%` 3-Stress、`93.94%` Tight、`65.97%` EESM-Nom；预注册 **`Global Holm m=5: 5/5 PASS`**（`p_Holm < 5.0e-4`） | [`PROTOCOL_REP20_LOCKED.md`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/PROTOCOL_REP20_LOCKED.md) · [`summary_v9_1_rep20.json`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) |
| **双盲集只读补充（非确证）** | `Lyap-CPPO-PID`（`9/9` 锁）、10 异种子独立重训（`5/5` 锁）、RL 必要性补充对照（`5/5` 锁） | ① 对适配集中式 `Lyap-CPPO-PID` 更强 `FinalIter` 削减压力失败 `48%/47%`、提升异步 `+7.00/+7.15 pp`（同选模口径 `+12.40/+15.51 pp` Stress、`+4.02/+4.53 pp` Async）；② 10 异种子重训复现 `99.94%` SLA（合并 CP 下界 `95.84%`）、`92.98%/91.15%` 3-Stress（较冻结低 `1.03/1.44 pp`）、`0/96`（2 ckpt×48 快照）零失配；③ 非因果上界 `90.54%/90.70%` Async（`PredVQ-RL` 达 `84%`）；零 RL 精确 `PredVQ_1Batch_BnB` 落后 `+10.99/+10.54 pp` 3-Stress（`PredVQ_2Batch_BnB` 跌至 `78.53%/77.24%`，`Causal_3Batch_RHC_LP` 异步落后 `22+ pp`）；双盲集 `CPPO Linear-46 BestVal` 95% CP 下界失守 $\delta=0.05$（`93.23%/91.80%`，合并 `94.48%`）且跨种子 SD 高 3 倍，冻结 255w MLP 胜 `+1.71/+1.89 pp` Async / `+1.76/+2.47 pp` 3-Stress / `+4.52/+5.58 pp` EESM20（重训版对 `CPPO Lin-46` 的 Async/Stress 不再自助法显著，稳健优势聚焦于 EESM-Nom/20 与可行性/方差稳定性） | [`summary_v9_1_ext_lyap_cppo_blind.json`](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) · [`summary_v9_1_blind_indep_retrain.json`](r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json) · [`summary_v9_1_blind_supp_controls.json`](r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json) |
| **非盲机制诊断（`DEV64`）** | `DEV64 [1016..1079]` 加固/OAT/跨栈/同优化器归因/Wilks-64（`10` 锁） | 32 臂 OAT 最大偏移 `0.00/0.15/0.47/2.97/0.28/2.50 pp`；Wilks-95% 64 次 16 常数联合 `±20%` 扰动 P95 偏移 `0.00/0.17/0.57/2.34/0.38/1.56 pp`；C++17 跨栈 `EESM-BLER20` 差（`-7.81` vs 前代 `-13.75 pp`）拆解为协议栈机制（`-22.50` vs `-32.35 pp`）与 `NR_MCS_TAB1`（`+14.69` vs `+18.60 pp`）；去跨批归因跌 `-1.24 pp` Async / `-1.98 pp` 3-Stress | [`summary_v9_1_dev64_oat_cpp_diag.json`](r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json) · [`summary_v9_1_dev64_rl_attrib_joint_sens.json`](r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json) · [`summary_v9_1_dev64_indep_retrain_joint64.json`](r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json) |
| **历史冻结盲测存档** | `v8 CERT18` (`5/6`), `v7.5 CERT17` (`5/5`), `v7 CERT16` (`10/12`), `v5.3 CERT15` (`16/18`), `v4..v4.6 CERT1..14` | 永久冻结、零覆盖、保留全部既有锁；仅作为论文 §IV-A 透明演进谱系与前代对照，**绝不覆盖现行 `v9.1` 结论或把早期受混杂/bug 影响的旧诊断当作当前事实** | [`CURRENT_DELIVERY.md`](CURRENT_DELIVERY.md) · [`ACTIVE_RESEARCH_STATE_HISTORY_20261210.md`](docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md) |

## 3. 现行硬边界与下一步待办

- **投稿前必做（唯一人工操作）**：IEEE ICC / GLOBECOM 主会为单盲审稿，EDAS 上传前需将 [`paper/icc_globecom_maintrack/main.tex`](paper/icc_globecom_maintrack/main.tex) 中的 `\doubleblindtrue` 切换为 `\doubleblindfalse` 并填写正式作者姓名/单位/资助信息，随后重新编译并复跑 `python tools/verify_paper_numbers.py` 确认仍为精确 6.00 页 PDF 1.4。
- **不新开盲测切片**：`CERT19` 与 `REP20` 已封板，不再新增 `CERT21` 或修改已锁定脚本/产物。
- **仓库维护红线**：
  1. **严禁运行 `git clean -fdx` 或批量清空 `r20_6g_tsn/artifacts/`**：`397/397` 锁中包含 34 个仅存本地未入 Git 的 `v4..v5.2` 历史锁定文件（`160.61 MiB`），且 `r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/` 为本机 Windows 唯一 C99/C++17 编译器；
  2. `tmp/vehicle_workcell_service_history_v1` 与 `tmp/cttc_lena_nr_v5_1` 仍被早期无线/多工位脚本引用，予以保留（已弃用的 `tmp/multistation_*` 缓存与 `pre-v4` 重型未跟踪轨迹已按白名单清理）；
  3. 长期研究目标与硕士论文边界仍以 [`THESIS_GOALS.md`](THESIS_GOALS.md) 为准。
<!-- one_screen_progress:end -->
