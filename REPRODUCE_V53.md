# v5.3 CERT15 复现与审计说明

> **历史存档说明**：本文件仅适用于已永久冻结的历史基线 `v5.3 CERT15`（下文第 8 节“无洁净室/无正式论文稿”等表述仅对应当时 2026-12-01 快照）。当前正式投稿主线为 `v9.1 PredVQ-RL`（`397/397` 锁、6.00 页 IEEE ICC/GLOBECOM 终稿与 19 命令洁净室包），请改查 [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md) 与 [`ACTIVE_RESEARCH_STATE.md`](ACTIVE_RESEARCH_STATE.md)。

## 1. 先看边界

`CERT15 [2704..2767]` 是**单次、零缓存、已冻结**的最终盲测。它已经完成并封板，**不要在同一个 CERT15 切片上重跑、改阈值或改协议**。

- 允许：只读审计、哈希核对、代码阅读、结果复算（基于已保存的 panel/summary）。
- 不允许：再次执行 `--final-cert15` 覆盖证据；这需要用户明确授权的新切片和新协议。

## 2. 环境

推荐环境来自 `requirements.txt`：

- Windows / Python `3.11.14`（3.10 最低，3.12 可用；不要用 3.14）。
- 先装 CUDA 版 PyTorch：
  `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`
- 再装：
  `pip install -r requirements.txt`
- 主要依赖：`numpy==2.4.6`、`matplotlib==3.10.9`、`torch==2.6.0+cu124`、`scipy==1.17.1`。

当前仓库没有 Docker/CI；干净机器上请先确认 Python 版本和 torch 源可用。

## 3. 当前 CERT15 所需输入

以下 6 个训练 bundle/规则文件已经被主脚本和锁清单引用；本次已随仓库上传，SHA-256 与 `V53_CERT_SHA256_LOCK.json` 一致：

| 文件 | 大小 | 作用 |
|---|---:|---|
| `r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json` | 150 KB | 主臂 `Asym`/`Shield` 训练 bundle |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | 617 KB | 信用/索引基线训练 bundle |
| `r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128/v46_ec_cppo_trained_bundle.json` | 146 KB | `V46` continuity reference |
| `r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json` | 78 KB | 同 PID `NoVQ` 对照 |
| `r20_6g_tsn/artifacts/hetero_vq_v4_stage_c8_final_freeze_20261127/c8_train120_tuned_rules.json` | 12 KB | 外部规则/调参锚点 |
| `r20_6g_tsn/artifacts/v5_1_unified_dev64_20261130/v52_oarc_v4_train120_tuned_rules.json` | 11 KB | `v5.2` 规则锚点 |

另需：

- `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/PROTOCOL_V5_3_CERT15.md`
- `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/V53_CERT_SHA256_LOCK.json`
- `r20_6g_tsn/std_rl/` 中已上传的代码
- `r20_6g_tsn/tests/test_v5_3_hardening.py`、`test_v5_oarc_v4_crosslayer.py`

## 4. 只读预检

`v5_3_unified_study.py` 中的 `verify_cert15_preflight_guard()` 会校验协议、113/113 历史锁，以及代码、checkpoint、规则文件与协议中的 SHA-256 是否逐比特一致。

可在项目根目录运行只读检查：

```bash
python -c "from pathlib import Path; from r20_6g_tsn.std_rl.v5_3_unified_study import verify_cert15_preflight_guard; print(verify_cert15_preflight_guard(Path('r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/PROTOCOL_V5_3_CERT15.md'), True))"
```

如果这里报缺文件或哈希不一致，先不要继续；说明输入不完整或工作区被改动。

更轻量、无需导入训练依赖的只读审计：

```bash
python tools/audit_v53_cert15.py
```

它会做三件事：核对 `18/18` SHA-256、从 panel 的逐 episode 记录重算主臂 10 个指标、确认 `ALL_4_COHERENT_GATES_PASS=False`。不训练、不重跑 CERT15。

当前图表包见 `docs/figures_v53_cert15/README.md`；旧 `docs/figures_cn/` 是 v4.6 旧图，不能混用。

## 5. 历史执行命令（仅供审计，不要重跑 CERT15）

`PROTOCOL_V5_3_CERT15.md` 中记录的原始命令是：

```bash
python -m r20_6g_tsn.std_rl.v5_3_unified_study \
  --final-cert15 \
  --confirm-locked-protocol r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/PROTOCOL_V5_3_CERT15.md \
  --i-accept-single-shot-cert15 \
  --workers 14
```

记录运行时间：`19,124.23s`（约 5 小时 18 分 44 秒），14 workers。  
**这条命令是历史执行记录，不是给当前仓库复跑用的。** 当前 CERT15 已冻结；再次运行会违反单次盲测边界。

## 6. 输出文件

执行会在 `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/` 生成/更新：

- `v53_panel1_main_ablations_cert.json`
- `v53_panel2_phy_cert.json`
- `v53_panel3_nonbler_tscai_cert.json`
- `v53_panel4_extval_pdcch_sens_cert.json`
- `summary_v53_cert.json`
- `REPORT_V53_CERT.md`
- `V53_CERT_SHA256_LOCK.json`

当前已保存的版本是冻结证据；不要用重跑覆盖。

## 7. 审计建议顺序

1. 先用上面的只读预检确认输入哈希。
2. 读 `V53_CERT_SHA256_LOCK.json` 的 `code_sha256`、`checkpoints_and_rules_sha256`、`outputs_sha256`。
3. 用 `summary_v53_cert.json` 的 `gates` 和 panel JSON 核对报告表格。
4. 用 `final_certification/evidence_manifest.json` 与 `run_index.json` 核对最终认证。
5. 最后才讨论方法质量和投稿定位；不要把“可审计”误写成“可独立重跑 CERT15”。

## 8. 当前未完成项

- 没有 Docker/CI 的 clean-room 一键复现。
- 没有当前 v5.3 论文稿；`docs/manuscript_cn_conference_draft.md` 是 `v4.6` 存档稿。
- 没有外部 SOTA 学习基线和系统级/硬件验证。
- `P2 CERT14`、`v4.6`、`v4.5`、`v4 C8` 的大体积历史 artifacts 未全部上传；只保留当前 CERT15 主链与 P2 summary。

这些是“顶刊 artifact / 独立复现”的剩余缺口；不影响当前对 CERT15 证据链的只读审计。
