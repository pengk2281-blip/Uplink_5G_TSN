# Archive 目录说明

本目录存放项目历史开发过程中产生的诊断脚本、历史文档、日志文件和备份。

归档日期：2026-08-07
归档文件总数：历史文件，数量随诊断备份变化

## 目录结构

### archive/diagnostics/ (47 files)
开发过程中用于排查问题的临时诊断脚本，文件名以 `_` 开头。
- `_audit_fig10*.py` — Fig.10 审计脚本
- `_diag_fig*.py` — 各图表诊断脚本
- `_test_round*.py` — 各轮次修复验证脚本
- `_check_*.py`, `_verify_*.py`, `_inspect_*.py` — 检查/验证脚本

### archive/scripts/ (34 files)
历史扫描、比较、验证脚本。
- `scan_*.py` — 参数扫描脚本
- `verify_fixes*.py` — 修复验证脚本
- `check_*.py`, `compare_*.py`, `diag_*.py` — 各类诊断脚本
- `extract_figures.py`, `plot_ceiling_response.py` — 历史绘图工具

### archive/logs/ (231 files)
日志、临时 JSON 结果和历史结果备份。
- `logs_*.txt` — 训练和绘图日志
- `*.log` — 各类操作日志
- `_*.json` — 临时诊断结果
- `results_history/` — results/ 目录的历史 .pkl/.json/.csv 备份 (121 files)

### archive/docs/ (16 files)
历史分析文档和过时说明。
- `HANDOFF_FIG10_ROUND11.md` — Round 11 交接文档
- `SPLIT_SIMULATION_PLOT_WORKFLOW.md` — 仿真/绘图分离工作流
- `UPSTREAM_FIG5_7_AUDIT_GPT.md` — Fig.5/7 审计
- `Uplink_5G_TSN_复现报告.md` — 复现报告
- `core_model_assumption_audit_*.md` — 核心模型假设审计
- `reproducibility_ceiling_assessment_*.md` — 可复现性天花板评估

### archive/paper_versions/ (5 files)
论文的多个版本和 PDF。
- `paper_v6.md`, `paper_analysis.md`, `paper_analysis_source.md`, `uplink_paper_converted.md`
- `A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf`

### archive/scratch/ (57 files)
临时实验目录，按日期组织。
- `2026-06-16-diagnostics/` — 早期 GB 容量、 eligibility、 SIC collision 诊断 (24 files)
- `2026-07-04-fig10-diagnostics/` — Fig.10 utilization 和 gate 诊断 (33 files)

## 当前项目根目录保留的核心文件

```
.
├── .gitignore
├── README.md
├── ARCHIVE.md              # 本文件
├── paper.md                # 论文原文
├── requirements.txt        # Python 依赖
├── run_all.bat             # Windows 运行脚本
├── run_all.sh              # Linux/Mac 运行脚本
├── system_model_v3.py      # 系统模型 (SystemParameters, ChannelModel, Flow, etc.)
├── mcg_gf_noma_v3.py       # MCG-GF-NOMA 框架 (GBEnhancedMCGGFNOMA, etc.)
├── cmappo_v3.py            # CMA-PPO 算法 (CMAPPOAgent, train_cmappo)
├── simulation_v4.py        # 主仿真系统 (TSNNetwork, AoS gate, etc.)
├── generate_paper_figures_v2.py  # 论文图表生成
├── train_cmappo_aligned.py      # CMA-PPO 训练脚本
├── reproduction/           # 复现模块 (assumptions, fig67, fig910, etc.)
├── models/                 # 训练好的模型 (.pt 文件)
├── results/                # calibration/fidelity 当前仿真结果
├── figures/                # calibration 当前生成的图表
├── figures_fidelity/       # fidelity 当前生成的图表
├── tests/                  # 单元测试
├── tools/                  # 诊断工具
└── archive/                # 历史文件归档 (本目录)
```

## 恢复说明

如需恢复某个归档文件，可从 `archive/` 对应子目录移回项目根目录。
归档操作未删除任何文件，仅做了位置移动。

## 2026-08-22 增补（R73 记忆卫生）

- `archive/scripts/` 新收 7 个历史一次性 bat：`run_b4_diagnosis.bat`、`run_r67_diagnosis.bat`、`run_r67_fig8_rerun.bat`、`run_r67c2_pipeline.bat`、`run_scg_v1_decode_parity.bat`、`run_r67c_fig678_rerun.bat`、`run_r67c_fig910_rerun.bat`（dual_track_statement §5/§7 引用已同步更新）。
- `archive/docs/` 新收 `Uplink_5G_TSN_复现评估报告_第2次修订_2026-08-06.md`（历史快照，已被 R67c→R73 演进超越）。
- 被推翻结论一览见 `docs/memory_hygiene.md`。
