# 当前研究状态

<!-- one_screen_progress:start -->
> **更新于 2026-12-11（唯一活跃真相页；`v4..v9.1` 逐轮完整过程记录已原样归档至 [`docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md`](docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md)，按版本交付入口见 [`CURRENT_DELIVERY.md`](CURRENT_DELIVERY.md)）**

## 1. 当前冻结主线与核心交付（`v9.1 PredVQ-RL` + `v9_2_harqfix` 字节守恒 C++17 与双池自助法审计）

- **主方法**：`PredVQ-RL`（`v9.1`，`256` 维浮点向量含 `255` 个活跃学习权重 + `1` 个保留槽位、零应用类别 ID [`contract-only`]、`0.00%` 事后改写、纯 16-UE 训练零重训外推至 20–32 UE、`2,160 B` 静态上下文零堆分配 ISO C99 内核实测 `16/32 UE P99 = 9.86 / 20.02 µs`）。
- **论文终稿（6.00 页 IEEE ICC / GLOBECOM 主会 `IEEEtran`）**：[`paper/icc_globecom_maintrack/main.tex`](paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](paper/icc_globecom_maintrack/README.md)。`\doubleblindtrue` 与 `\doubleblindfalse` 双模式均编译为精确 **6.00 页 US Letter PDF 1.4、`0` `Overfull \hbox`、`0` `Warning`、100% 字体嵌入**，已按 2026-12-11 独立法医评审完成全部 16 项辩证修订（含 Prop. 1 门开/线缆出口分离、去“伪物理上界”表述、无验证泄露 `IndepRetrain_FinalIter` 锚定、20k 双池独立种子自助法与字节守恒 C++17 替换）。
- **全链路核验与匿名复现包**：
  - 密码学锁：**`400/400` SHA-256 锁**全过（`397` 历史与 `v9.1` 冻结锁逐比特未改 + `3` 字节守恒 C++17 `v9_2_harqfix` 与 20k 双池自助法新锁）。
  - 论文七门禁溯源：[`tools/verify_paper_numbers.py`](tools/verify_paper_numbers.py) 与 [`tools/verify_paper_numbers_v9_1.py`](tools/verify_paper_numbers_v9_1.py) 全过。
  - 双盲洁净室包：[`tools/build_anonymous_artifact.py`](tools/build_anonymous_artifact.py) -> `dist/anonymous_predvq_rl_icc_globecom.zip`（隔离临时目录实跑 **`21/21` 命令全过**，含 `v9_2_harqfix` 字节守恒单元测试、C99/C++17 原生编译与 `--no-compiler` 回退，`leaks=0`）。
  - 外部评审一键核查路径见 [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md)，论文完整数值与边界摘要见 [`PAPER_STATUS.md`](PAPER_STATUS.md)。

## 2. 证据认识论分层总表（严禁跨层混读）

| 层级 | 切片 / 实验包 | 核心实证结果（均经 JSON 原件核实） | 主入口 |
| :--- | :--- | :--- | :--- |
| **主确证盲测** | `CERT19 [3000..3103]`（`N=104`, `10` 种子，`12/12` 锁） | `PredVQ-RL Adapt`（`0.00%` ovr）：`100.00%` SLA（`0/3,120`, 95% CP 下界 `96.52%`）、`76.23%` Async、`94.01%` 3-Stress、`91.92%` Tight；预注册 **`Global Holm m=6: 6/6 PASS`**（`p_Holm < 6.0e-4`）；`0/288`（6 臂×48 快照）C++17 零失配 | [`REPORT_V9_1_CERT19_FINAL.md`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/REPORT_V9_1_CERT19_FINAL.md) · [`summary_v9_1_cert19.json`](r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json) |
| **零改动异回合复现** | `REP20 [4000..4103]`（`N=104`, `10` 种子，`5/5` 锁） | 冻结权重零改动：`99.97%` SLA（`1/3,120`；两盲集合并 `1/6,240 = 99.98%`）、`75.99%` Async、`92.60%` 3-Stress、`93.94%` Tight、`65.97%` EESM-Nom；预注册 **`Global Holm m=5: 5/5 PASS`**（`p_Holm < 5.0e-4`） | [`PROTOCOL_REP20_LOCKED.md`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/PROTOCOL_REP20_LOCKED.md) · [`summary_v9_1_rep20.json`](r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json) |
| **双盲集只读补充与修复审计（非确证）** | `Lyap-CPPO-PID`（`9/9` 锁）、10 异种子重训（`5/5` 锁）、RL 归因对照（`5/5` 锁）、字节守恒 C++17 `v9_2_harqfix` 与 20k 双池自助法（`3/3` 锁） | ① 对适配集中式 `Lyap-CPPO-PID` 更强 `FinalIter` 削减压力失败 `48%/47%`、提升异步 `+7.00/+7.15 pp`（同选模口径 `67%/68%`）；② 10 异种子重训因打乱 `[0,911]` 存在验证集重叠（原版 `[0,887]` 零重叠，盲集仍严格隔离），故以**无验证泄露 `FinalIter`** 锚定：`99.94%` SLA（`95.84%` CP [`205/208`]）、`93.11%/91.38%` 3-Stress（较冻结 `-0.90/-1.22 pp`, 双池 $p_{\mathrm{2p}}=0.0577, 0.0428$）；③ `1-Batch Non-Causal Ref.` 短视 2 槽特权参考 `90.54%/90.70%`（非物理上界）；零 RL `PredVQ_1Batch_BnB` 落后 `+10.99/+10.54 pp` 3-Stress（`PredVQ_2Batch_BnB` 跌至 `78.53%/77.24%`，`3-Batch RHC-LP` 落后 `22+ pp`）；`CPPO Lin-46 BestVal` 达 `203/208=97.60%`（双侧 CP `94.48%`、单侧 `95.01% >= 95%`，`FinalIter 97.35%`）但压力跨种子 SD 高 3 倍，20k 双池自助法下 `IndepRetrain_FinalIter` 对其 Async/Stress 不显著（$p_{\mathrm{2p}}\ge 0.071$），稳健优势集中于 **EESM-Nom（`+1.45/+1.74`, `+1.83/+1.94 pp`, $p_{\mathrm{2p}}\le 0.0019$）**、**EESM20（`+4.33/+5.29 pp` vs BestVal, $p_{\mathrm{2p}}\le 0.0247$）** 及 `3×` 更低跨种子压力 SD；④ **字节守恒 C++17 `v9_2_harqfix`**：修复旧版部分重传 NACK 覆写余留段缺陷（原版主盲集 `83,018` 次触发丢 `32.5 MB`），修复后全回合 `0 B` 丢失、`0` 不守恒、`0/384` 零失配，C++17 `Exog. BLER20` 升至 `93.2%`（对 `Hard-PLC+RL` `94.0%` 仅差 `-0.9 pp`）、`EESM20` 升至 `90.5%`（前代 `92.9%` 异步低 `-4.68 pp`，与 Python 符号一致，撤回旧版伪反转）、双盲集同步跨栈差均收至 `-2.31 pp`，如实披露 `32-UE Tight-6` 上 `Lyap Val-Sel` `74.28%` 略胜 `PredVQ` `73.26%` | [`summary_v9_1_ext_lyap_cppo_blind.json`](r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json) · [`summary_v9_1_blind_indep_retrain.json`](r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json) · [`summary_v9_1_blind_supp_controls.json`](r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json) · [`summary_v9_1_harqfix_and_stats.json`](r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json) |
| **非盲机制诊断（`DEV64`）** | `DEV64 [1016..1079]` 加固/OAT/跨栈/同优化器归因/Wilks-64（`10` 锁） | 32 臂 OAT 最大偏移 `0.00/0.15/0.47/2.97/0.28/2.50 pp`；Wilks-95% 64 次 16 常数联合 `±20%` 扰动 P95 偏移 `0.00/0.17/0.57/2.34/0.38/1.56 pp`；C++17 跨栈 `EESM-BLER20` 差（`-7.81` vs 前代 `-13.75 pp`）拆解为协议栈机制（`-22.50` vs `-32.35 pp`）与 `NR_MCS_TAB1`（`+14.69` vs `+18.60 pp`）；去跨批归因跌 `-1.24 pp` Async / `-1.98 pp` 3-Stress | [`summary_v9_1_dev64_oat_cpp_diag.json`](r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json) · [`summary_v9_1_dev64_rl_attrib_joint_sens.json`](r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json) · [`summary_v9_1_dev64_indep_retrain_joint64.json`](r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json) |
| **历史冻结盲测存档** | `v8 CERT18` (`5/6`), `v7.5 CERT17` (`5/5`), `v7 CERT16` (`10/12`), `v5.3 CERT15` (`16/18`), `v4..v4.6 CERT1..14` | 永久冻结、零覆盖、保留全部既有锁；仅作为论文 §IV-A 透明演进谱系与前代对照，**绝不覆盖现行 `v9.1` 结论或把早期受混杂/bug 影响的旧诊断当作当前事实** | [`CURRENT_DELIVERY.md`](CURRENT_DELIVERY.md) · [`ACTIVE_RESEARCH_STATE_HISTORY_20261210.md`](docs/archive/ACTIVE_RESEARCH_STATE_HISTORY_20261210.md) |

## 3. 现行硬边界与下一步待办

- **投稿前必做（唯一人工操作）**：IEEE ICC / GLOBECOM 主会为单盲审稿，EDAS 上传前需将 [`paper/icc_globecom_maintrack/main.tex`](paper/icc_globecom_maintrack/main.tex) 中的 `\doubleblindtrue` 切换为 `\doubleblindfalse` 并填写正式作者姓名/单位/资助信息，随后重新编译并复跑 `python tools/verify_paper_numbers.py` 确认仍为精确 6.00 页 PDF 1.4。
- **不新开盲测切片**：`CERT19` 与 `REP20` 已封板，不再新增 `CERT21` 或修改已锁定脚本/产物。
- **仓库维护红线**：
  1. **严禁运行 `git clean -fdx` 或批量清空 `r20_6g_tsn/artifacts/`**：`400/400` 锁中包含 34 个仅存本地未入 Git 的 `v4..v5.2` 历史锁定文件（`160.61 MiB`），且 `r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/` 为本机 Windows 唯一 C99/C++17 编译器；
  2. `tmp/vehicle_workcell_service_history_v1` 与 `tmp/cttc_lena_nr_v5_1` 仍被早期无线/多工位脚本引用，予以保留（已弃用的 `tmp/multistation_*` 缓存与 `pre-v4` 重型未跟踪轨迹已按白名单清理）；
  3. 长期研究目标与硕士论文边界仍以 [`THESIS_GOALS.md`](THESIS_GOALS.md) 为准。
<!-- one_screen_progress:end -->
