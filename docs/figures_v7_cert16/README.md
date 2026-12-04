# v7 (`OARC-v5`) CERT16 出版与外审图表包

本目录完全由**已冻结的单次盲测 `v7 CERT16 [2768..2831]` 证据**自动生成（纯 Python 标准库，零重跑、零修改冻结数据）。
- 数据源：`r20_6g_tsn/artifacts/v7_cert16_final_20261203/summary_v7_cert.json`
- 生成脚本：`python tools/generate_v7_cert16_figures.py`（全部 SVG 通过零溢出、零文本重叠与无内部代号校验）
- 只读审计脚本：`python tools/audit_v7_cert16.py`（校验 `19/19` SHA-256 锁 + 协议 + 回执，并从原始逐回合面板重算 15 项核心指标）

## 文件清单

| 文件 | 内容与评审用途 |
|---|---|
| `fig1_v7_pareto_aet_stress3.svg` | 全主臂 AET vs 3-Stress 前沿分布（含 `RD`、`FixedPLC+Res`、`909p DeepMLP`、`BnB v2` 与 `NoVQ` 帕累托曲线） |
| `fig2_v7_vq_frontier_and_shield_2x2.svg` | (a) VQ 前沿外移（含 909p 外部 DeepMLP 独立复现 `+8.87 pp`）；(b) 10 种子无混杂 `2×2 Train-Shield × Val-Select` 与改写率对比 |
| `fig3_v7_clean_phy_ldpc_and_tscai.svg` | (a) 审计项 01/09 清零后的连续 PHY 与 TS 38.214 T5.1.3.1-1 LDPC 抽象；(b) `CausalTSCAI v2` & `15%` 丢包 `NoisySR` |
| `fig4_v7_envelope_and_latency.svg` | (a) `0.50x–1.50x` 负载扫描 vs 100%-SLA 非因果 Oracle；(b) `32 UE` 拥塞在线微秒延迟与 `500 µs` PDCCH 预算违约率 |
| `fig5_v7_global_holm_m12_forest.svg` | 全研究单一 `Global Holm-Bonferroni (m = 12, FWER <= 0.05)` 森林图（如实展示 `10/12` 显著及 `C02/C08` 边界） |
| `table1_v7_cert16_main_arms.{csv,md}` | 27 臂冻结盲测完整总表（供外审直接核对与论文制表） |
