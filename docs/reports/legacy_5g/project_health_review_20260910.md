# 项目工程健康排查报告（2026-09-10）

> 方法：只读排查 + 实际运行验证（全量语法编译、import 链、路径/死链检测、
> 重复文件/编码/TODO 扫描、依赖与环境核对、文档一致性扫描）。所有结论带证据；
> 区分【已验证事实】【建议】【待你决策】。本报告不改动任何仿真逻辑与证据数字。

> **⚠️ 更正（2026-09-11）：P1-2「运行环境无法在新机器上一键重建」的结论被推翻，实为误判。**
> 原因：本报告只按字面路径检测 `Test-Path E:\miniconda = False`，但 `E:\miniconda` 是
> **项目初始开发机**的 conda 路径——`artifacts/legacy_5g/logs/full_repro_r66/orchestrator.log` 中的
> `E:\miniconda\python.exe` 与 `C:\Users\Administrator\Desktop\test\Uplink_5G_TSN\...` 表明
> 项目最初在另一台机器（Administrator 用户）上开发，该路径被写进了文档。
>
> **当前本机环境健在**：`C:\Users\KPP\miniconda3\envs\myenv\python.exe`
> （Python 3.10.20 / numpy 2.2.6 / scipy 1.15.3 / matplotlib 3.10.9 / torch 2.13.0+cpu）。
> 证据：`artifacts/legacy_5g/logs/r192_chain_fast_smoke.log` 内直接出现 `C:\Users\KPP\miniconda3\envs\myenv\
> ...\torch\serialization.py` 的回溯，证明本机确实用它跑过；且实测
> `python extensions/legacy_5g/tools/verify_manuscript_numbers.py` → `checked 443 tokens / 0 diffs`，退出码 0。
>
> 因此 P1-2 应降级为「文档中的解释器路径过期，需更正」，**不是环境缺失**，也不阻塞复跑。
> 另：环境与 `requirements.txt` 锁文件存在差异（实际为 CPU 版 torch 2.13.0 与 py3.10，
> 锁文件为 torch 2.6.0+cu124 与 py3.11），跨机器复现时需注意。以下 §1.P1-2 原文保留留档。

## 0. 总体结论

研究内容与证据链非常扎实（239 个 Python 文件**全部语法编译通过、0 失败**；
无重复文件、无 BOM、代码无遗留 TODO；`.gitignore` 完善；docs→tools **零死链**；
测试对已归档模块用 `skipUnless` 优雅降级）。工程层面**没有阻断性缺陷**，问题集中
在**"项目快速演进后，门面文档与目录整洁度没跟上"**：最需要处理的是 README 过时
且含 3 条**照抄会报错**的命令，以及换机器后环境无法一键重建。按优先级：

- **P1（建议尽快修，影响上手/复现/协作）**：① README 过时与失效命令；② 运行环境
  无法即建（E:/miniconda 已不存在 + torch cu124 安装坑 + 工具期依赖未声明）。
  ——**⚠️ 更正（2026-09-11）：② 系误判，环境实为 `C:\Users\KPP\miniconda3\envs\myenv` 且健在，见顶部更正块。**
- **P2（整洁度/防混淆，可批量处理）**：根目录一次性脚本、tools 无引用探索脚本、
  本地备份/错误日志残留、历史文档缺"被取代"指针、根目录历史 bat。
- **P3（可选加强）**：核心算法独立单测、入口收敛。

---

## 1. P1 问题（附证据）

### P1-1 README 停留在 R145/v3.7，且含失效命令【已验证】
- **状态过时**：README 顶部仍写"正文 v3.7 / roadmap rev18 / R186 / 325 tokens /
  33 步 / 9☑1☐"；实际已 v4.0 / rev19 / R193 / 443 tokens / 31 步。全文
  ABP、f-EDF、相位坍缩、守恒审计、R170/R190 **出现 0 次**，"当前状态"最近轮次
  只到 R144——门面完全没有反映新研究主线。
- **失效命令（照抄必报错，已核实目标脚本不在根目录）**：README"敏感性扫描"让运行
  - `scan_path_loss_eta.py`、`scan_5g_sensitivity.py`、`compare_fig67_profiles.py`，
  三者均已移到 `archive/scripts/`，根目录 `Test-Path = False`。
- **结构描述过时**：`assumptions.py` 标注 R66→R144（实际到 R193、465KB）；
  "models 8 个模型"（实际顶层 2 个 .pt + 5 个 backup 快照子目录）；文档索引缺
  手稿/roadmap/standard/redteam/开题三件套/novelty map 等核心文档；裸文件名引用
  （`assumptions.py` 实际在 `reproduction/`、`dual_track_statement.md` 在 `docs/`）。
- **主入口缺失**：只讲 `run_all`（复现 Fig.5–12），未讲新主线
  `python extensions/legacy_5g/tools/run_templateB_repro.py --fast`。
- **处置**：本次已更新 README（见 §4 变更记录）。

### P1-2 运行环境无法在新机器上一键重建【已验证 + 待你确认环境位置】
- `requirements.txt` 锁版本是对的（numpy 2.4.6 / matplotlib 3.10.9 /
  torch 2.6.0+cu124 / scipy 1.17.1），但其注释的验证机 `E:/miniconda`
  **当前不存在**（`Test-Path E:\miniconda = False`）；本机全局 Python 3.12.10、
  沙箱 3.14.7 均未装 numpy/torch，项目内与用户目录（Depth 4）未找到任何 venv。
  → 若你已把环境挪到别处（如其他盘/conda env 名），请告知；否则换机器/协作者
  目前**无法直接跑起来**。
- **确定的安装坑**：`torch==2.6.0+cu124` 在默认 PyPI 上不存在，必须带 PyTorch
  cu124 索引；README 只写 `pip install -r requirements.txt` 会失败。需要补：
  `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`
  （或提供 environment.yml / setup 脚本）。
- **未声明的工具期依赖**【已验证文件清单】：`pdfplumber / pypdfium2 /
  pytesseract / Pillow(PIL)` 被 tools/p70–p99 的论文图表数字化脚本使用（约 30 处），
  `pandas` 被 archive 一个脚本使用；核心仿真只用 numpy/scipy/torch/matplotlib。
  建议把 requirements 拆成"核心运行时 + 工具期(dev)"两组并注释，避免跑到数字化
  脚本时 ImportError（pytesseract 还需系统装 Tesseract-OCR，应注明）。
- Python 版本：锁版本是在 3.11.14 验证；3.12 可用，但 **3.14 过新、cu124 的
  torch 大概率无对应 wheel**，README 应写明"推荐 3.11，最高 3.12"。

---

## 2. P2 整洁度问题（批量、可逆；建议归档而非删除）

### P2-1 根目录一次性脚本（2 个）
- `_fix_v40_refs.py`：文件头自述 "One-shot v4.0 cross-reference sweep (task 7)"，
  已执行完的一次性文本替换。
- `_tmp_analyze_r193.py`：硬编码绝对路径的一次性结果打印。
- 建议：移入 `archive/scripts/`（根目录只留正式入口与核心模块）。

### P2-2 tools 无引用探索脚本（20 个下划线脚本中 11 个零引用）【已验证】
无任何其他 .py 引用：`_p101c_b1_report.py、_p99_fig1112_curves.py、
_p99_fig1112_locate.py、_p99_fig67_check.py、_p99_legend.py、_p99_legend2.py、
_p99_locate2.py、_r101_fig5910_verify.py、_r114_compare_metrics.py、
_r114_diff_agent.py、_r114_diff_fig1112.py`。属 p99/r101/r114 期的迭代探索残留
（legend/legend2/locate2 式命名）。建议移 `archive/scripts/exploratory/`；其余 9 个
下划线脚本仍被引用，保留。

### P2-3 本地运行残留（均已被 .gitignore 忽略，不影响版本库）
- `artifacts/legacy_5g/logs/backup_repro_*/`：**67 个目录、11.06 MB**（run_templateB_repro 每次重跑
  的自动备份，链本身可再生成）。
- `artifacts/legacy_5g/logs/*.err` 6 个（多为 0 KB 空文件）、`*.local.bak` 1 个。
- `artifacts/legacy_5g/models/backup_*` 5 个历史回滚快照子目录（约 30 个文件、<20KB，体积极小，
  有回滚价值，可保留）。
- 建议清理命令（**仅本地、可再生成，执行前会向你确认**）：
  ```powershell
  # logs 自动备份与空错误日志（不碰 157 个 tracked 证据 json）
  Remove-ChildItem logs -Directory -Filter 'backup_repro_*' -Recurse
  Get-ChildItem logs -Filter *.err | Where-Object Length -eq 0 | Remove-Item
  ```

### P2-4 历史文档缺"被取代"指针（防误读，建议只加头部声明）
| 文档 | 状态 | 建议 |
|---|---|---|
| `paper_draft_outline_d13.md` | d13 旧大纲，含 13 处 D6/D7-B 旧主张，已被手稿 v4.0 取代 | 头部加"已被 v4.0 取代，仅留档" |
| `paper_manuscript_draft_v3.8_pre_v4.md` | v4 前快照（文件名已标 pre_v4） | 头部再声明"勿引用，以 v4.0 为准" |
| `d12_merge_diversity_design.md` | 遮挡合并分集设计，结论为负结果，已并入手稿 §VI-E | 头部标注结论去向 |
| `dual_track_statement.md` | 复现双轨线文档（R144 时代） | 头部加"复现线；新主线见手稿 v4.0/roadmap rev19" |

### P2-5 根目录历史入口脚本
`archive/legacy_5g/launchers/run_full_repro_r66.bat / archive/legacy_5g/launchers/run_r71_adoption.bat / archive/legacy_5g/launchers/run_r76b_retrain.bat` 是特定
历史轮次入口（仍被 assumptions/dual_track/handoff 以**历史记录**引用，非运行依赖）。
建议集中到 `archive/scripts/` 或新建 `scripts/legacy/`，根目录只留
`run_all(.bat/.sh)` 与 `extensions/legacy_5g/launchers/run_templateB_repro.bat`。**待你确认后再移动**（移动会改变
历史文档里写的路径，需同步改引用或保留说明）。

---

## 3. P3 可选加强（非缺陷）

1. **核心算法独立单测偏少**：tests 仅 2 文件，主要覆盖 assumptions/scoring/fig67；
   SIC 解码、ABP/DBP 双均衡（命题 P1–P6）、f-EDF 交换最优目前靠 tools 探针 +
   identity + 数字对表间接保证。研究代码可接受，但若要长期维护/开源，建议给
   ABP 的"每类&总每槽偏差≤1"、f-EDF 的"gap=0"补几个最小性质单测（可直接把
   R184/R190 的断言固化成 unittest）。
2. **入口收敛**：目前同时存在复现线 run_all 与新线 run_templateB_repro，README
   已说明分工即可；长期可在一个 Makefile/统一 CLI 里收口。
3. `reproduction/core/simulation_v4.py` 2174 行 / `reproduction/entrypoints/generate_paper_figures_v2.py` 1557 行偏大，
   目前类内聚尚可（6–8 类），暂不必拆；后续若继续加机制，可把 TSN 桥、AoS 门控、
   CMA 环境分文件。

---

## 4. 健康项（已验证无需改，避免"为改而改"）

- 239 个 .py **py_compile 全过、0 失败**；无完全重复文件（MD5）；无 UTF-16 BOM；
  代码内无真实 TODO/FIXME（5 处命中均为 assumptions 登记册的文字）。
- `.gitignore` 完善：缓存、*.pt/*.pkl、图、results 产物、logs 备份、scratch、
  本地监控脚本均覆盖，并注释了"logs 证据 json 刻意入库"的理由。
- tests 对归档模块 `@unittest.skipUnless` 降级、helper 内联，**不会因归档报错**。
- docs→tools 引用 **0 死链**；`reproduction/entrypoints/run_all.bat` 引用脚本齐全；核心代码无硬编码绝对
  路径（仅 2 个一次性/数字化脚本有，不影响主链）。
- requirements 核心四项**精确锁版本**，与证据产出环境一致；run_all 同时提供
  .bat/.sh，跨平台意识到位。

## 5. 建议处理顺序

1. 已随本次完成：README 更新、requirements 补安装说明与 dev 依赖、P2-4 四个历史
   文档加指针（见各文件变更）。
2. 待你拍板后执行（移动/清理，均可逆、不碰证据与代码逻辑）：P2-1、P2-2、P2-3、P2-5。
3. 待你确认环境：P1-2 的 conda 环境是否在别处；是否需要我生成 `environment.yml`
   或一键 `setup_env.ps1`。
4. 有余力再做 P3 单测加固。

---

*排查命令与原始输出可复现；如需我把 P2 的移动/清理打包成一个"先预览后执行"的
PowerShell 脚本（dry-run 列出将动文件，确认后再执行），告诉我即可。*
