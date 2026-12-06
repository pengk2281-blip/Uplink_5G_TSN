# 外部评审与主会核查指南（`v7.5 CERT17` 处女盲测 + `v7.6` 零新盲测审稿加固 + 全链路 `313/313` SHA-256 锁）

本文件为 IEEE ICC / GLOBECOM 审稿人与独立复现者提供最短核查路径。当前仓库包含严格物理隔离、总计 **`313` 个文件 SHA-256 锁定**（`189` 早期锁 + `19` `v7 DEV` + `19` `v7 CERT16` + `14` `v7.1` + `19` `v7.2` + `19` `v7.3` + `12` `v7.3.1` + `10` `v7.4` + `9` `v7.5 CERT17` + **`3` `v7.6` 审稿加固**）与 **`41/41` 项核心单元测试**的完整证据链：

1. **新主方法家族 `HARQSlack_225p_VQ` 的唯一独立处女盲测确认 `v7.5 CERT17 [2832..2895]`（`9/9` 新锁，主策略与非坍塌 `5s` QMIX 权重 `100%` 冻结零重训）**：
   - **独立盲测确证（闭合 `S0-1` & `S1 #8`）**：执行前全库 `CERT17` 历史引用为 `0`；`Op1..Op3 = 3/3 True`，单一预注册主确认族 **`Global Holm-Bonferroni (m = 5, FWER <= 0.05): 5 / 5 True`**（并列报出 10,000 次分簇配对自助法 `p` 与精确回合符号检验 `p`）——推荐部署点 `HARQSlack_225p_VQ_Backstop`（`100.00%` SLA / **`76.07%` Async Timely Rate** / `0.21%` 改写；零屏障 `Raw` 为 **`100.00% / 76.10% / 0.00%` 改写**，末轮零选模 `FinalIter` 为 **`100.00% / 76.30%`**）显著胜：
     - `C1` 同采集器 `HARQSlack_225p_NoVQ_lam6.0_Backstop`：**`+6.53 pp [+4.64, +8.19]`**（`Holm p < 5.0e-4`, `64/0/0, sign p = 1.08e-19`）；
     - `C2` 真 `0`-RL 参数纯规则 `FixedPLCPrio_PureVQDPP`：**`+13.55 pp [+11.94, +14.90]`**（`Holm p < 5.0e-4`, `64/0/0`）；
     - `C3` `40` 参数单层线性 CEM-RL `LinearIdx_CEM_40p_Backstop`：**`+3.80 pp [+2.01, +5.33]` 异步及 `+6.19 pp` `3-Stress`**（`Holm p < 5.0e-4`, `64/0/0`；`Raw vs Raw` 亦胜 `+3.33 pp` 异步 / `+8.85 pp` `3-Stress`）；
     - `C4` 等外壳非坍塌 `5s` 双层 `QMIX_2Tier_5s_Stab_FullOARCShell`：**`+8.43 pp [+6.62, +10.15]`**（改写率 `0.21% vs 12.08%`, `Holm p < 5.0e-4`, `64/0/0`；`Raw` 胜 `QMIX BestVal / FinalIter` `+8.24 / +7.75 pp`）；
     - `C5` 单批精确组合求解器 `CausalExact1Batch_BnB_v2`：**`+4.65 pp [+3.13, +5.79]`**（`Holm p < 5.0e-4`, `64/0/0`）。
   - **参数化解析窗口、跨帧时序 `\kappa_U1=3` 平移与次级超参数扫描（闭合 `S1 #4/#7` & `v7.6`）**：闭合导出单 TB `U1` 1 次 HARQ 重传存活窗口 `[14.60, 14.92] ms`，`DEV64` `5` 点扫描（`12.0, 13.5, 14.6, 16.0, 19.6 ms`）证实 `(14.50, 19.50] ms` 平台区 `14.6` 与 `16.0 ms` 逐比特等价；`v7.6` 在零新盲测下进一步验证分体式 MAC `\Delta_fb = 5.50 ms`（`\kappa_U1 = 3`）平移平台 `(19.50, 24.50] ms` 内 `19.60` 与 `22.0 ms` 再次逐比特等价、如实披露类内混合截止期静态规则对照（`86.22% vs 85.30%` Dev 异步率），并验证 `\beta_U1, K, w_fair` 7 组扫描全部保持 `99.84%–100.00%` Raw SLA（`100.00%` Backstop）。
   - **对称运行点权衡与显式泛化反例披露（闭合 `S0-2`, `S1 #2..#4`）**：将 `FixedPLCPrio_LearnedRes`（`12/16` UE 运行我方 225p RL）单列为内部混合消融（4-PLC 下 `75.63%` 异步、`InF BLER20` 与 `Backstop` 同为 `77.19%`、`OLLA-Shock 99.22%`、`3-Stress 90.05%`，8-PLC `mix_plc_heavy` 下跌至 `92.19%` vs `Backstop 99.69%`）；对称披露 `Backstop` 在宽带 `InF BLER20` 提升 **`+4.38 pp`（`72.81% -> 77.19%`）**、在多码块 PRB 饱和 `eesm_bler20` 回落 **`-3.44 pp`（`80.00% -> 76.56%`）**；明确披露宽带轻载 `scale_24ue / scale_32ue` 异步率低 `-0.97..-1.95 pp`、C++17 `cpp_32ue_congested`（全臂 `100%` SLA 充裕区 `LinearIdx 88.98% vs VQ_Backstop 85.94%`）及开发修订集 `CONF_CLEAN64` `MultiCell-ICI` 反例。
2. **方法修订与训练阶段存档 `v7.4`（`CONF_CLEAN64 [1400..1463]`，`10/10` 锁，诚实标为开发修订集）**：提供 `HARQSlack_225p_VQ` 权重、同采集器 `NoVQ (lam=2.2..8.0)` 权重、全 `5s` 非坍塌 QMIX 权重及 `13` 类策略 C++17 `v7.4` 源码。
3. **旧一代主臂历史盲测与复现存档 `v7 CERT16` / `v7.1..v7.3.1`（`291` 锁）**：完整保留旧主臂 `SlotAligned_v7` 在 `CERT16`（`10/12`）、`DEV_HELD64`（`2/3`）、`HELD_CONF64`（`4/4`）与 `CONF_CLEAN64`（`4/4`）的全部历史记录，不混用、不覆盖。

---

## 1. 三分钟一键只读审计与端到端洁净室源码复现

```powershell
# 1) 只读审计全部八代锁定包（310 既有锁 + 3 v7.6 审稿加固锁 = 313/313 SHA-256 锁）
python tools/audit_v7_cert16.py
python tools/audit_v7_1_maintrack.py
python tools/audit_v7_2_final.py
python tools/audit_v7_3_final.py
python tools/audit_v7_3_1_final.py
python tools/audit_v7_4_final.py
python tools/audit_v7_5_cert17.py
python tools/audit_v7_6_fortification.py

# 2) 真·端到端洁净室从源码编译 + CERT17 鲜活仿真复现（隔离临时目录编译 C99 与 C++17，核验 0 授权失配与 0.000000000 数值偏差）
python tools/verify_cleanroom_v7_5.py

# 3) 运行 v7..v7.6 全部 41 项核心单元测试
python -m unittest discover -s r20_6g_tsn/tests -p "test_v7*.py"
# 4) 核验 6 页 IEEEtran 投稿论文五门禁溯源（313/313 锁、133 项数值全集对齐、20 组同现语义绑定、0 工程代号泄露、严格 6 页 PDF）
python tools/verify_paper_numbers.py
```

- **6 页 IEEE ICC / GLOBECOM 正式投稿论文（`IEEEtran` 源码与编译 PDF）**：[`paper/icc_globecom_maintrack/main.tex`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.tex) · [`paper/icc_globecom_maintrack/main.pdf`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/main.pdf) · [`paper/icc_globecom_maintrack/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/paper/icc_globecom_maintrack/README.md)。
- **6 页 IEEE ICC / GLOBECOM 最终图表与三表入口（锚定处女盲测 `CERT17`）**：[`docs/figures_v7_5_icc_final/README.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_5_icc_final/README.md) · [`TABLES_V7_5_ICC_CERT17_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_5_icc_final/TABLES_V7_5_ICC_CERT17_FINAL.md) · [`REPORT_V7_5_CERT17_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/REPORT_V7_5_CERT17_FINAL.md)。

---

## 2. 跨代切片角色、负面结果、对称权衡与执行勘误透明总账

| 编号 | 切片角色 / 边界 / 勘误项 | 经 JSON 原件程序化核实的精确结论 | 证据原件 |
|---|---|---|---|
| **`PROPOSED-BLIND`** | **`v7.5 CERT17 [2832..2895]` 新主方法唯一处女盲测**（`0` 重训，`Global Holm m=5: 5/5 True`） | `VQ_Backstop` `100.00% / 76.07%`（`0.21%` ovr），`VQ_Raw` `100.00% / 76.10%`（`FinalIter 76.30%`）；`C1..C5` 胜 `NoVQ6 (+6.53 pp)`、`FixedPLC_Pure (+13.55 pp)`、`LinearIdx_40p (+3.80 pp)`、`5s QMIX_FullShell (+8.43 pp)`、`BnB_v2 (+4.65 pp)` 全过 Holm | [`summary_v7_5_cert17.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/summary_v7_5_cert17.json) |
| **`PRIOR-BLIND`** | `v7 CERT16 [2768..2831]` 上一代 `SlotAligned_v7` 历史盲测（`Global Holm m=12: 10/12`, `ALL=False`） | 明确归属旧主臂（不冒充 `HARQSlack` 盲测）；原样保留 `C02 vs LinearIdx (+1.01 pp, Holm=0.0630)` 与 `C08 vs FixedR3 (p=0.3605)` | [`summary_v7_cert.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_cert16_final_20261203/summary_v7_cert.json) |
| **`DEV-REV`** | `DEV_HELD64` (`v7.1: 2/3`)、`HELD_CONF64` (`v7.2: 4/4`)、`CONF_CLEAN64` (`v7.3..v7.4`) | 诚实将 `CONF_CLEAN64` 定位于多轮方法修订集（`out-of-training-sample`）；`DEV64` `5` 点 `tau_u0` 扫描确认 `(14.50, 19.50] ms` 零敏平台 | [`v75_tau_u0_5point_sensitivity_dev64.json`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/v75_tau_u0_5point_sensitivity_dev64.json) |
| **`TRADEOFF`** | `Backstop` 双向信道效应、内部混合消融与宽带轻载反例 | `CERT17` 上 `Backstop` 在 `InF BLER20` 增 `+4.38 pp (72.8%->77.2%)`、在多码块 `eesm_bler20` 降 `-3.44 pp (80.0%->76.6%)`；`scale_24/32ue` 异步率低 `-0.97..-1.95 pp`；C++17 `cpp_32ue_congested` 全臂 `100%` SLA 下 `LinearIdx 88.98% vs 85.94%`；`CONF_CLEAN64 MultiCell-ICI` 静态规则略高（`95.3% vs 93.6%`） | [`TABLES_V7_5_ICC_CERT17_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/docs/figures_v7_5_icc_final/TABLES_V7_5_ICC_CERT17_FINAL.md) |
| **`GUARD-LOG`** | 协议守卫记录、冻结报告第 15/90 行措辞范围勘误与分簇下界 | 公开锁定 `PROTOCOL_V7_5_CERT17_PRE_EXEC_ORIGINAL.md`；勘误备忘：(1) 锁定文件 `REPORT_V7_5_CERT17_FINAL.md` 第 15 行旧模板句 `outperforming Backstop on 4-PLC wideband erasures` 对应 `CERT17` `InF BLER20` 实为 `77.19% == 77.19%` 打平（优势在 `OLLA-Shock 99.22% vs 96.56%`）；(2) 第 90 行 `differ by ~2-3 pp` 仅指标称工况（`+0.64 pp`），在 `BLER20 / EESM` 冲击下 C++17 因 5-bit Short-BSR 量化与 8 异步 HARQ 进程使绝对回合 SLA 低 `8–13 pp`（`67.8% vs 77.19%`、`72.7% vs 76.56%`），但 16 UE 排序完全一致；(3) 分簇有效双侧 95% Clopper-Pearson 下界为 `94.40%`（`0/64` 独立回合，单侧 `95.43%`）与 `98.10%`（`0/192` 回合×子工况） | [`REPORT_V7_5_CERT17_FINAL.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/REPORT_V7_5_CERT17_FINAL.md) |
