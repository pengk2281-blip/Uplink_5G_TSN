# 项目全面扫描报告

> 扫描时间：2026-09-14 10:30 ｜ 对象：`Uplink_5G_TSN` 全仓库
> 方法：文件树遍历 + git 跟踪状态比对 + 忽略规则验证 + 目录体积统计
> 结论：**仓库总 34 MB（不含 .git），可安全瘦身约 12 MB、减少约 73 个冗余目录**，另发现 3 处规则漏洞与 6 处观感瑕疵。
>
> 📌 **快照性质与后续更正**：本文是 **10:30 时点**的只读体检快照。其中若干计数在
> **同日的清理动作后**已变化（如 `artifacts/legacy_5g/logs/` 已瘦身、`docs/` 已收敛、`tools/` 数目已复核）。
> 凡已变化处，正文均以 `⚠️ 数字更正` 就地标注，并在 **§八 执行记录** 汇总终值。
> **引用本文数字时，请优先取 §八 的"最终状态"，不要把第一、三节的原始快照当作当前值。**

---

## 一、总体体检

| 指标 | 数值（10:30 快照） | 评价 | 复核后现值 |
|---|---|---|---|
| 工作区总大小 | 34 MB | 可接受（大产物已基本排除） | **23 MB**（清理后） |
| `.git` 仓库 | 4.1 MB | 健康（未见历史膨胀） | **5.0 MB** |
| 已跟踪文件 | 527 个 | 偏多 | **511 个** |
| 未跟踪（被忽略） | 约 200+ 个 | 规则生效 | — |
| 顶层散落文件 | 21 个 | **偏乱，建议收敛** | **21 个**（PDF 已归位） |
| 顶层目录 | 12 个 | 合理 | 12 个 |

> ⚠️ **数字更正**：右列"复核后现值"为 2026-09-14 12:0x 实测（`du -sh --exclude=.git` /
> `git ls-files`）。`tracked 511` 与快照 527 的差异来自清理期的 `git rm --cached`
> 与 R168-R186 归档提交，**非本文结论受影响**。

**一句话判断**：仓库的"忽略规则"整体是健康的（`*.pt` / `*.pkl` / `artifacts/legacy_5g/figures/` / `output/` / `backup_repro_*` 都正确排除了），但存在**三类可优化项**：① 规则本身有 3 处漏网；② `tools/` 与 `artifacts/legacy_5g/logs/` 里有大量历史噪音；③ 顶层文件与同族文档需要收敛。

---

## 二、P0：忽略规则的三处漏洞（建议立即修）

### 2.1 `artifacts/legacy_5g/models/*.metadata.json` 漏网子目录

**问题**：现有规则写的是 `artifacts/legacy_5g/models/*.metadata.json`，通配符 `*` **不跨目录**，因此只挡住 `artifacts/legacy_5g/models/` 直接子级的 metadata，而 `artifacts/legacy_5g/models/backup_*/` 下的同类文件全部漏过。

**证据**：
```
artifacts/legacy_5g/models/cmappo_heavy_beta_d6phi75.pt.metadata.json  -> IGNORED      ✓
artifacts/legacy_5g/models/backup_pre_p101/xxx.pt.metadata.json        -> NOT ignored  ✗
```
**后果**：`artifacts/legacy_5g/models/` 有 **30 个已跟踪文件，全部是 backup 目录下的 metadata**，而对应的 `.pt` 权重文件反而被忽略——即"模型没了、说明书留下了"。这些 metadata 单独存在无意义。

**修法**：把规则改为
```gitignore
artifacts/legacy_5g/models/**/*.metadata.json
```
（或在 `artifacts/legacy_5g/models/` 段落统一用 `**/`）然后 `git rm --cached` 掉那 30 个孤儿 metadata。

### 2.2 `~$开题报告.docx` 未忽略

Word 未正常关闭残留的锁文件（162 字节），当前显示为 `?? ` 未跟踪但**不时产生 git 噪音**。

**修法**：`.gitignore` 加一行 `~$*`。

### 2.3 `开题报告.docx` 未忽略也未跟踪

生成物（61 KB）现在两头不靠：既没进版本库，也没被忽略，每次 `git status` 都会以 `??` 形式出现。**需要二选一**：要么正式入库（它是交付物），要么加入忽略（它可从 HTML 重新生成）。建议**按 `.gitignore` 现有精神（大产物不入库）加入忽略**。

---

## 三、P1：`tools/` 与 `artifacts/legacy_5g/logs/` 的历史噪音

### 3.1 `tools/`：194 个文件，其中约 79 个是一次性脚本

> ⚠️ **数字更正（2026-09-14 12:0x 复核）**：本节原文写"226 个文件 / 已跟踪 187 个"，
> 系扫描时（10:30）的文件树计数；实际以 git 为准应为
> **`tools/` 共 194 个已跟踪文件**（193 个 `.py` + 1 个 `README.md`），
> 磁盘同数（无未跟踪残留）。下方分组表已按实测刷新。

**分组统计**（已跟踪 194 个）：

| 组 | 数量 | 性质 |
|---|---|---|
| `perturb_*` | 41 | 扰动实验族（系列性，**保留**） |
| `_` 开头（下划线） | 54 | 一次性诊断/探针脚本（**含 R122/R125 等新增，保留**） |
| `p70_*` | 18 | Fig.10 像素级取证（**一次性**） |
| `p71_*` / `p99_*` | 14（9+5） | Fig.9/11-12 取证（**一次性**） |
| `paper_*` | 13 | 论文产出工具（保留） |
| 无前缀 | 17 | 混杂（需逐个判定） |
| 其他 `pNN/rNN/dNN` | 60+ | 分期工具（保留） |

**关键观察**：`tools/` 里 **30 个 `.py` 小于 3 KB**——这些几乎全是"跑一次看一眼"的探针。`archive/scripts/` 已经存在同类归档（**42 个文件**），说明**项目本身已有归档惯例**，只是没有贯彻。

**建议**：新建 `tools/forensics/`，把 `p70_*`（18 个）、`p71_*`（9 个）、`p99_*`（5 个）、`_*`（20 个）共 **52 个文件**整体移入。这样：
- `tools/` 顶层从 194 → 约 142 个
- 一次性取证脚本与常用工具分离，`ls tools/` 不再淹没在一堆 `p70_fig10_*.py` 里
- **不动内容、不改导入**，纯位置调整（需确认无脚本互相 `import`）

### 3.2 `artifacts/legacy_5g/logs/`：67 个 `backup_repro_*` 目录（12 MB）

这些目录**已被正确忽略**（`artifacts/legacy_5g/logs/backup_repro_*/` 规则生效），但**物理上仍占用 12 MB 磁盘**。

**性质**：`extensions/legacy_5g/tools/run_templateB_repro.py` 在重跑探针前的自动备份，理论上可经链路重新生成。

**建议**：
- **保守做法**：保留最近 2–3 个，其余打包成 `artifacts/legacy_5g/logs/_archive_backups.tar.gz`（可省约 10 MB）
- **激进做法**：全部删除（可省 12 MB）——但请先确认没有任何脚本按时间戳路径回读这些备份

---

## 四、P2：顶层与文档的收敛

### 4.1 顶层散落 21 个文件

| 类别 | 文件 | 建议 |
|---|---|---|
| 入口文档 | `README.md` `GEMINI.md` `archive/README.md` | 保留（入口三件套） |
| 参数表 | `reproduction/configs/Table_III_参数表.json` / `.md` | ~~移入 `docs/` 或 `reproduction/`~~ → **确认不动**（登记册要求留在 root，见 §8.2b） |
| 论文原文 | `A_Joint_Flow_...pdf` (3.8 MB) | ~~移入 `archive/`~~ → **已移入 `archive/paper_versions/`**（修复 40 个脚本，见 §8.3） |
| 旧手稿 | `docs/literature/original_paper.md` (84 KB) | **已判定为原论文全文**，加标识保留（见 §8.4）；**不是**过期草稿 |
| Word 产物 | `开题报告.docx` + `~$` 锁文件 | 见 §2.2 / §2.3 |
| 运行脚本 | 7 个 `.py` + 6 个 `.bat/.sh` | **保留**（核心代码与入口，位置合理） |

### 4.2 文档同族冗余

| 族 | 份数 | 位置 | 建议 |
|---|---|---|---|
| `thesis_proposal_*` | **4** | `docs/` ×3 + `docs/history/` ×1 | ~~只留 v3、v4~~ → **已收敛**：v2/v3 移入 `docs/history/`，`docs/` 顶层只剩 v4（见 §8.1） |
| `paper_manuscript*` | 2 | `docs/` + `docs/history/` | 已正确分层，**保持** |
| `paper_blindtest*` | 2 | `docs/`（reader_packet / sheet） | 职能不同，**保持** |

**注意**：`docs/` 现 24 个文件、1.1 MB，其中 `TCCN_positive_contribution_standard.md`(115 KB) / `dual_track_statement.md`(101 KB) / `paper_innovation_roadmap.md`(99 KB) / `paper_manuscript_draft.md`(150 KB) 四个大文档占了大头。这些是**权威文档，不建议动**。

### 4.3 已正确归档、无需处理

- `archive/paper_versions` + `archive/scripts`（46 文件）✓
- `docs/history/`（4 文件，含 124 KB 的 v3.8 旧手稿）✓
- `artifacts/legacy_5g/results/` 仅留 `README.md` ✓
- `tests/` 仅 2 个测试文件 ✓

---

## 五、值得肯定、不要动的部分

| 项 | 原因 |
|---|---|
| `.gitignore` 的整体设计 | 有**大段注释说明为什么忽略/为什么不忽略**（如 `artifacts/legacy_5g/logs/` 刻意保留证据 JSON），这是极好的实践 |
| `artifacts/legacy_5g/logs/*.json` 证据入库策略 | 被 `docs/design/legacy_5g/dual_track_statement.md §7` 的数据溯源引用，**动不得** |
| `archive/` + `docs/history/` 两层归档 | 边界清晰，说明历史管理有章法 |
| 根目录 7 个核心 `.py` | `simulation_v4` / `mcg_gf_noma_v3` / `cmappo_v3` 等是主代码，位置合理 |
| `reproduction/assumptions.py`（488 KB） | 登记册，权威文件 |
| `.workbuddy/` | 记忆与构建脚本，**系统提示明确要求不得删除** |

---

## 六、按优先级的行动清单

| 优先级 | 事项 | 预计收益 | 风险 |
|---|---|---|---|
| **P0** | 修 `artifacts/legacy_5g/models/**/*.metadata.json` 规则 + `git rm --cached` 30 个孤儿 metadata | 消除规则漏洞 | 无（只是不再跟踪） |
| **P0** | `.gitignore` 补 `~$*`；决定 `开题报告.docx` 去留 | 消除 status 噪音 | 无 |
| **P1** | ~~`tools/` 下 52 个取证脚本移入 `tools/forensics/`~~ → **改为在 `docs/archive/tools_index_20260914.md` 建索引** | 顶层可读性提升 | 无（原方案会废掉 45 个脚本，见 §8.2a） |
| **P1** | `artifacts/legacy_5g/logs/backup_repro_*` 保留最近 3 个 | 省 11 MB | 中（需确认无回读）→ **已完成** |
| **P2** | 顶层 PDF / `Table_III_*` / `docs/literature/original_paper.md` 归位 | 顶层收敛 | 低（PDF 已归位并修复 40 脚本；Table_III 确认不动） |
| **P2** | `docs/thesis_proposal_*` 收敛 | docs 同族 4→1 | 低 → **已完成** |

---

## 七、需要你决策的三个问题

1. **`artifacts/legacy_5g/logs/backup_repro_*`（12 MB，67 个目录）**：打包保留还是直接删？（我倾向"保留最近 3 个 + 其余打包"，稳妥且省 ~10 MB）
2. **`开题报告.docx`**：入库还是忽略？（我倾向忽略，因为它可从 `thesis_proposal_v4` 重新生成）
3. **顶层 `docs/literature/original_paper.md`（84 KB）**：与 `docs/design/legacy_5g/paper_manuscript_draft.md` 内容不同，是早期版本还是另有用途？过期则移入 `archive/`。

---

*本报告仅为扫描与建议，未对仓库做任何修改。确认后我再动手。*

---

## 八、执行记录（2026-09-14 当日闭环）

### 8.1 已执行

| # | 事项 | 结果 |
|---|---|---|
| P0-1 | `artifacts/legacy_5g/models/**/*.metadata.json` 规则 | ✅ 已修；`git rm -r --cached artifacts/legacy_5g/models/` 后跟踪数 30→0；5 条路径实测 IGNORED |
| P0-2 | `~$*` 锁文件忽略 | ✅ 已加；`git status` 不再出现 `~$` 噪音 |
| P0-3 | `开题报告.docx` 去留 | ✅ 按用户裁定**忽略**（可从 v4 重生成） |
| P1-1 | `artifacts/legacy_5g/logs/backup_repro_*` | ✅ 保留最近 3 个，删 64 目录 / 89 文件 / 11.04 MB；`artifacts/legacy_5g/logs/` 20→8.1 MB |
| P1-2 | `tools/` 取证脚本归类 | ⚠️ **改为建索引**，不同意原"迁入 forensics"建议（见 8.2） |
| P2-1 | 顶层 PDF 归位 | ✅ 移入 `archive/paper_versions/`（**修复了 40 个脚本**，见 8.3） |
| P2-1b | 顶层 `Table_III_*` 归位 | ❌ **确认不动**（登记册明文要求留在 repo root，见 8.2） |
| P2-2 | `thesis_proposal_*` 收敛 | ✅ v2/v3 移入 `docs/history/`；`docs/` 顶层只剩 v4 |
| P2-3 | `docs/literature/original_paper.md` 判定 | ✅ 确认是**原论文全文**，已加文件标识（见 8.4） |

**净收益**：工作区 34 MB → 23 MB；`artifacts/legacy_5g/logs/` 砍掉 11 MB；`tools/` 顶层可读性由索引补足；
`docs/` 同族文档 4→1（+3 归档）。

### 8.2 两处**推翻了原建议**（重要）

**(a) 取证脚本不要迁入 `tools/forensics/`。**
原建议称"低风险，纯挪位置"。实测**不成立**：

- **45/52** 个脚本用 `ROOT = Path(__file__).resolve().parents[1]` 定位项目根。
  挪进 `tools/forensics/` 后 `parents[1]` 会指向 `tools/`，**45 个脚本全部失效**。
- **39/52** 个脚本的路径已被 `reproduction/assumptions.py` 登记为证据溯源
  （如 `archive/legacy_5g/tools/p99_fig8_digitize_main.py`、`archive/legacy_5g/tools/_r102_verify.py`），
  移动会使登记册引用失效。
- **替代方案**：物理位置不动，改为重写 `docs/archive/tools_index_20260914.md` 第三、四节建完整索引
  （32 个逆向工程 + 20 个历史探针，逐条一句话职责），零破坏。

**(b) `reproduction/configs/Table_III_参数表.md/.json` 不要移入 `docs/`。**
`reproduction/assumptions.py:1363` 与 `docs/design/legacy_5g/dual_track_statement.md:256` 明文写
"（repo root）"/"仓库根目录"，移动会**使登记文字与事实不符**。故留在根目录。

### 8.3 PDF 归位的真相：不是"占位"，而是**丢失的归档件**

原报告把 PDF 列为"顶层占位、移入 archive 即可"。**实际比这严重得多**：

- 所有数字化脚本都是按 `ROOT / "archive" / "paper_versions" / "<pdf>"` 取文件的。
- 但 PDF **实际在项目根目录**，`archive/paper_versions/` 里只有 4 个 `.md`。
- **后果：约 40 个脚本此前一直是坏的**（找不到 PDF）。
- `archive/README.md` 原本就写着 `archive/paper_versions/ (5 files)` 并列出该 PDF——
  即**归档说明是对的，文件却放错了地方**。
- **修复**：移回 `archive/paper_versions/` → 实测 **40/40 个脚本路径可解析**（原先 0 个）。
  > ℹ️ **精确计数（2026-09-14 12:0x 复核）**：以 `grep` 全量统计，**实际依赖该 PDF 的脚本为 42 个**，
  > 全部路径可解析。本文各处"约 40 个 / 40/40"为当时的口径，与此一致（差 2 个属统计口径差异）。
  目录现在正好 5 个文件，与 `archive/README.md` 一致。
- **已完成清退**：根目录那份副本初因 **WPS PDF 阅读器持有文件句柄**无法改名/删除；
  用户关闭 WPS 后，先改名 `.bak-duplicate` → 校验 sha256 一致 → 彻底删除。
  **根目录现无任何 `.pdf` 文件**，`archive/paper_versions/` 正好 5 个文件。
  收尾脚本 `.workbuddy/retire_root_pdf.py`（幂等、带 sha256 安全校验）留作备用。

### 8.4 `docs/literature/original_paper.md` 标识

已确认是原论文全文（Zhao et al., TCCN Vol.12 2026），在文件顶部加
`<!-- 【文件标识】 -->` 注释块，并同步锐化 README 两处描述，
点明"原论文 ≠ `docs/design/legacy_5g/paper_manuscript_draft.md`（本项目手稿）"。

### 8.5 收尾与状态

- ~~根目录 PDF 副本的清退（被占用，需关 WPS）~~ → **已完成**（见 §8.3）。
- 根目录 7 个核心 `.py` / 6 个 `.bat|.sh`：**确认保留**，位置合理。

**最终状态**：根目录无 `.pdf`；`archive/paper_versions/` = 5 文件（与 `archive/README.md` 一致）；
`docs/` 顶层开题报告仅 v4；依赖 PDF 的 42 个脚本全部可解析。**三项清理全部闭环。**

> ⚠️ **索引覆盖率的更正（2026-09-14 12:0x 随机抽样审计发现）**：
> 上文原写"`docs/archive/tools_index_20260914.md` 52 脚本索引 1:1 完整"——该表述**仅对当时约定的 52 个取证脚本子集成立**，
> **不等于覆盖整个 `tools/` 目录**。实测 `tools/` 共 **193 个 `.py`**，README 索引覆盖其中
> **约 70 个（36.3%）**，其余 123 个由 `docs/design/legacy_5g/dual_track_statement.md` 逐条登记
> （`p72`~`p100` 系列、`perturb_*` 门禁族、`paper_*` 汇总、`tools/diagnostics/` 等）。
> **权威清单是 `git ls-files 'tools/*.py'`**；已在 `docs/archive/tools_index_20260914.md` 顶部加
> "覆盖范围声明"澄清边界。此处一并更正，避免"1:1 完整"被误读为全目录覆盖。

### 8.6 二次随机抽样审计（2026-09-14 12:07，新种子排除首轮样本）

对 14 个新抽样文件（`archive/scripts/` 3、`tools/` 7、`tools/diagnostics/` 1、
`tests/` 1、`reproduction/` 1、根目录 1）逐份精读 + 实测，**未发现代码与文档行为不一致**：

| 核验项 | 方法 | 结果 |
|---|---|---|
| `p97d` 载频 2.5GHz 是否真采纳 | 读 `artifacts/legacy_5g/logs/p97d_*.json` 判据 + 查 `reproduction/core/system_model_v3.py` | ✅ `ADOPT=true`；代码 `carrier_frequency_ghz=2.5`（R76 NR n41）在位 |
| `paper_arrival_balance_dual_summary.py` 输出可复现 | **重跑脚本，比对 539 行数据** | ✅ **数据逐位一致**，仅 `generated` 时间戳变化 |
| 该 summary 的 5 个输入 + 2 个输出 | 逐文件存在性检查 | ✅ 全在（含 `artifacts/legacy_5g/logs/perturb_*` 4 个 gate json） |
| `paper_*_summary` 2 个"零文档引用"脚本 | 全仓引用检索 | ✅ 由 `extensions/legacy_5g/tools/run_templateB_repro.py` 编排调用，**非孤儿** |
| `reproduction/__init__.py` 的 `__all__` 7 模块 | 逐模块存在性 | ✅ 7/7 在位 |
| 单测 / G0 门禁 | 实跑 | ✅ 48 OK（10 skip / 1 xfail）；443 tokens 0 diffs |

**结论**：代码实现层在第二轮抽样中同样未发现偏差；**基础门禁实测数字与文档逐位吻合**。
本轮**未修改任何脚本**。

**修正的文档问题（本轮）**：
1. §一/§3.1 的计数陈旧（226→194、187→194、<3KB 45→30、archive 46→42）——已就地更正。
2. §8.5 "52 脚本索引 1:1 完整"表述过宽（实为覆盖 36.3%）——已更正并指向权威清单。
3. `docs/archive/tools_index_20260914.md` 顶部补"覆盖范围声明"（本轮前一次审计已加）。

