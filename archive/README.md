# Archive 目录说明

## 2026-09-30结构整理

新增 `legacy_5g/tools/` 保存157个历史研究工具；`document_build_20260930/`、`presentation_build_20260930/` 与 `presentation_workspace_20260930/` 保存历史构建源文件及文字证据，生成预览与依赖安装已清理。`document_drafts_20260930/` 保存旧稿。完整清单及校验位于 `reorganization/20260930/`。旧学术资料在 `../docs/archive/`。

部分历史工具仍被当前扩展显式调用，位置记录于 `../extensions/legacy_5g/tool_registry.json`。历史构建和旧一次性启动脚本保留作追溯材料，不作为当前入口；当前命令见根README和reproduction、extensions说明。

下文保留此前归档记录，其旧路径及数量按记录日期理解。

本目录存放项目历史开发过程中仍需保留的脚本与论文原文（其余无引用历史文件已清理）。

归档日期：2026-08-07
清理日期：2026-09-02（删除 diagnostics/docs/figures_history/logs/models_backup/root_scripts_r39_r63/scratch 共 7 个子目录——无任何生产/工具/测试引用；均被 git 跟踪，可通过 git 历史恢复）

## 目录结构

### archive/scripts/ (40 files)
历史扫描、比较、验证脚本。
- `scan_*.py` — 参数扫描脚本
- `verify_fixes*.py` — 修复验证脚本
- `check_*.py`, `compare_*.py`, `diag_*.py` — 各类诊断脚本
- `extract_figures.py`, `plot_ceiling_response.py` — 历史绘图工具
- `run_*.bat` — 历史一次性整线运行脚本（tests/ 与 docs/dual_track_statement.md 引用）

### archive/paper_versions/ (5 files)
论文的多个版本和 PDF（tools/p70_* 数字化工具与 simulation_v4.py 引用）。
- `paper_v6.md`, `paper_analysis.md`, `paper_analysis_source.md`, `uplink_paper_converted.md`
- `A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf`

> **2026-09-14 更正**：该 PDF 此前误置于项目根目录，导致约 40 个数字化脚本
> （`tools/p70_*` / `p71_*` / `p99_*`，均按 `ROOT/archive/paper_versions/…pdf` 定位）
> 全部无法运行。已移回本目录，引用全部修复（实测 40/40 可解析）。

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
已清理的历史文件（2026-09-02）可通过 git 历史恢复：`git log --diff-filter=D -- archive/`。
归档操作未删除任何文件，仅做了位置移动。

## 2026-08-22 增补（R73 记忆卫生）

- `archive/scripts/` 新收 7 个历史一次性 bat：`run_b4_diagnosis.bat`、`run_r67_diagnosis.bat`、`run_r67_fig8_rerun.bat`、`run_r67c2_pipeline.bat`、`run_scg_v1_decode_parity.bat`、`run_r67c_fig678_rerun.bat`、`run_r67c_fig910_rerun.bat`（dual_track_statement §5/§7 引用已同步更新）。
- `archive/docs/` 新收 `Uplink_5G_TSN_复现评估报告_第2次修订_2026-08-06.md`（历史快照，已被 R67c→R73 演进超越；该目录已于 2026-09-02 清理，原文可在 git 历史查看）。
- 被推翻结论一览见 `docs/memory_hygiene.md`。

## 2026-09-14 增补（项目结构精简）

- `archive/paper_versions/` **收回归位的 PDF**：该 PDF 此前遗留在项目根目录，
  已移回本目录（详见上方 §paper_versions 的更正说明）。
  **根目录重复副本已于同日清除，根目录现无任何 `.pdf` 文件。**
- `docs/history/` 新收 2 个过期开题版本：
  - `thesis_proposal_skeleton_v2.md`（v2，被 v3 取代）
  - `thesis_proposal_v3.md`（v3，被 v4 取代）
  - 与既有的 `thesis_proposal_skeleton.md`（v1）合流。**当前有效版仅
    `docs/thesis_proposal_v4_student_voice.md` 一份。**
  - 同步更新的引用：`README.md`、`docs/proposal_material_consistency_checklist.md`、
    `docs/5G_TSN_开题工作与原论文对比及组会答辩报告.md`，以及 v1/v2/v3 三份文件各自的
    版本说明头（均已标注"已归档/请改用 v4"）。
- `tools/README.md` 重写第三、四节：为 52 个取证脚本建立完整索引
  （32 个逆向工程 + 20 个历史探针），并修掉原文因 `\x0b`/`\x0c` 控制字符导致的
  `verify_`→`erify_`、`figures`→`igures` 等损坏。

> **未采纳**：将 `tools/` 下 52 个取证脚本物理迁入 `tools/forensics/`。
> 原因：45 个脚本用 `ROOT = Path(__file__).resolve().parents[1]` 定位项目根，
> 移动一层会使全部失效；且 39 个脚本的路径已被 `reproduction/assumptions.py`
> 登记为证据溯源。**改为在 `tools/README.md` 建立索引，物理位置保持不变。**
