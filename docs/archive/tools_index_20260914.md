# Tools Directory Index & Architecture Guide (工具脚本索引与架构说明)

> **导读说明**：
> 本目录包含项目在**原论文逆向复现（R0~R150）**、**机制提出与门禁验证（R170~R193）** 以及 **Q1 顶刊理论加固** 全过程中积累的脚本。
> 为保持历史门禁与自动化测试脚本的绝对兼容性，脚本物理路径保持原样，在此提供清晰的**功能四级分类导航**。
>
> ⚠️ **覆盖范围声明（2026-09-14 审计更正）**：
> 本索引**不是** `tools/` 的完整清单。磁盘实测 `tools/` 下共 **193 个 `.py`**，
> 本文件收录其中约 **70 个**（三、四两节共 52 个取证/探针脚本 + 一、二两节的核心生产与门禁工具），
> 其余约 123 个为**已由 `docs/design/legacy_5g/dual_track_statement.md` 逐条登记**的历史探针
> （`p72`~`p100` 系列、`perturb_*` 门禁族、`paper_*` 汇总脚本、`tools/diagnostics/` 等）。
> **权威来源是 `docs/design/legacy_5g/dual_track_statement.md` + `reproduction/assumptions.py`**，
> 本文件只对其中"需要一句话说明用途"的部分做导航。
> 判断某脚本是否在用、用途为何，请以登记册为准，不要以"未出现在本文件"为据。
> 完整清单可用 `git ls-files 'tools/*.py'` 获取。

---

## 一、 顶刊核心生产与论文生成工具 (Core Production & Gates)
*写论文、复跑门禁与复现核心图表首选以下工具：*

1. **verify_manuscript_numbers.py**
   - **作用**：论文数据 G0 级最强门禁脚本。自动对齐权威日志 JSON 与论文草稿正文，逐位核验 443 项数值 Token（必须为 0 diffs PASS）。
2. **q1_analytical_numerical_validation.py**
   - **作用**：面向 IEEE JSAC/TWC/TII 的 Q1 五大理论支柱验证探针（含闭式碰撞推导、SNC 尾部时延界、瑞利衰落+PCE 复合信道、零信令 Pareto 优化）。数据落盘至 artifacts/legacy_5g/logs/q1_analytical_numerical_validation.json。
3. **paper_d13_figures.py & paper_d13_fig_main_result.py**
   - **作用**：生成论文核心主结果图（Fig. 12、Fig. 13、Fig. 14），产出至 artifacts/legacy_5g/figures/paper_d13/。
4. **paper_fedf_fig15.py**
   - **作用**：生成论文 Fig. 15（f-EDF 桥接两层修复瀑布图与容量证书图）。
5. **repro_time_table.py**
   - **作用**：统计并生成全证据链各阶段机器复现耗时附录表（artifacts/legacy_5g/logs/repro_time_table.md）。
6. **derive_pap_gap_envelope.py**（R206）
   - **作用**：PAP（相位指派问题）间隙包络。**simulation-free 结构计数**，复用 R184 的
     census/ordering/槽构造器，对每个 cell 计数比较 ABP/DBP 实际值 vs 琴生下界 vs
     Taylor 包络，并**显式报告凸窗口 $\bar M<2N_{CTU}$ 内/外**（越界后 $F$ 转凹、下界变上界）。
     数据落盘 `artifacts/legacy_5g/logs/pap_gap_envelope.json/md`。支撑理论文档 §1.5 与手稿 §IV-B 定理 1 + 命题 P10。

---

## 二、 核心机制正交门禁测试脚本 (Mechanism & Protocol Gates)
*用于回归验证各个核心机制的边界鲁棒性（R170~R193）：*

- **到达均衡机制族 (ABP / DBP)**：
  - perturb_arrival_balance_gate.py: 300 子帧到达均衡主门禁
  - perturb_arrival_balance_gate_1000sf.py: 1000 子帧大规模稳定门禁
  - perturb_arrival_balance_dual_gate.py: 双均衡 DBP 构造门禁
  - perturb_arrival_balance_churn_index_gate.py: 设备动态加入/退出（Churn）零重写门禁
  - perturb_arrival_balance_ksweep_gate.py: 任意 K（2~32）结构泛化门禁
  - perturb_balance_coverage_gate.py: 部分部署执行覆盖率（240 格网格）门禁
- **网关鲜度感知批调度 (f-EDF)**：
  - perturb_gb_edf_probe.py: 网关鲜度调度发现探针
  - perturb_fedf_extension_gate.py: f-EDF 双因子正交叠加门禁
  - r190_fedf_optimality_verify.py: f-EDF 离线二分匹配最优性与容量证书证明
  - r191_fedf_stacking_fullgrid.py: 1000 子帧全网格叠加增益验证
- **认知层格点分类器**：
  - perturb_phi_estimator_gate.py: 100ms 周期流占比与相位谱快速估计门禁
  - perturb_phi_estimator_robustness_gate.py: 观测损坏与丢包下的估计器鲁棒性门禁

---

## 三、 原论文图表逆向工程工具 (Historical Reverse-Engineering, R0~R150)
*早期从原 IEEE TCCN 论文 PDF（矢量路径）及渲染图中逆向提取曲线、像素坐标与刻度的专用工具（保留作为审计证据）。*
*共 **32 个脚本**（p70 18 / p71 9 / p99 5），约 96 KB。*

> ⚠️ **重要：这些脚本的路径已登记在 `reproduction/assumptions.py` 中作为证据溯源**
> （如 `archive/legacy_5g/tools/p99_fig8_digitize_main.py`、`archive/legacy_5g/tools/p70_fig10_values.py`）。
> 且其中 45 个脚本用 `ROOT = Path(__file__).resolve().parents[1]` 定位项目根目录，
> **因此不可移动到子目录**（挪一层会使 parents[1] 指向 tools/ 而非项目根，脚本立即失效）。
> 若需归类，请只在本文件维护索引，不要改动物理位置。

### 3.1 Fig.10 时延/利用率数字化（`p70_fig10_*` 17 个 + 2 个时延分解/偏差诊断，共 19 个）
*Fig.10（2×2 面板：a/b 时延、c/d 利用率），PDF 第 13 页矢量图。*

| 脚本 | 作用 |
| :--- | :--- |
| `p70_fig10_digitize.py` | **主数字化脚本**：从 PDF 矢量路径精确提取 Fig.10 数据 |
| `p70_fig10_pixel_extract.py` | 从高分辨率渲染图按颜色提取各面板数据点像素坐标 |
| `p70_fig10_values.py` | 【关键】像素位置 → 数值，输出论文原图数字化数据 |
| `p70_fig10_vector.py` | 提取四面板内矢量对象（曲线/线段），按颜色分组 |
| `p70_fig10_curves.py` | 提取面板内大跨度折线（数据曲线）完整点列 |
| `p70_fig10_colors.py` | 枚举面板曲线 (stroke, fill) 颜色组合，找蓝色曲线 |
| `p70_fig10_ticks.py` | 提取各面板坐标轴刻度线位置（标定用） |
| `p70_fig10_glyphs.py` | 提取刻度标签字形簇（矢量），确定标签中心与刻度对齐 |
| `p70_fig10_ocr.py` | pytesseract 识别各面板坐标轴刻度标签数值 |
| `p70_fig10_labels_text.py` | 提取刻度标签文本字符及位置 |
| `p70_fig10_labelbars.py` | 高倍率渲染刻度标签条，供视觉读数 |
| `p70_fig10_labelcrops.py` | scale-12 完整面板裁剪（含轴标签+图例） |
| `p70_fig10_inside_text.py` | OCR 定位各面板内部图例文字位置 |
| `p70_fig10_locate.py` | 提取四面板周围全部文字标签（刻度/轴标/图例） |
| `p70_fig10_crop.py` | 高分辨率渲染右栏图区并裁剪保存 |
| `p70_fig10_dumpzone.py` | 面板 a 周围标签带全部矢量对象（诊断） |
| `p70_fig10_verify_fix.py` | 验证 latency 口径修正后的 Fig.10 数值 vs 论文数字化值 |
| `p70_latency_decomposition.py` | 分解 Fig.10(a) cl_la 场景复现时延构成（aos+gw_wait+hop_slot） |
| `p71_fig10_gap_diagnosis.py` | Fig.10 复现 vs 论文数字化值偏差的根因量化 |

### 3.2 Fig.9 成功传输流数数字化（`p71_fig9_*`，8 个）
*Fig.9（a/b：成功传输流数 vs 注入流数），PDF 第 12 页矢量图。*

| 脚本 | 作用 |
| :--- | :--- |
| `p71_fig9_digitize.py` | **主数字化脚本**：从 PDF 矢量路径精确提取 Fig.9 数据 |
| `p71_fig9_values.py` | 【关键】marker 提取 + 轴标定，输出数字化数值 |
| `p71_fig9_markers.py` | 像素级 marker 提取（12 个数据 x 位置垂直条带扫描） |
| `p71_fig9_ocr.py` | OCR y 轴标签 + 枚举全部矢量对象 |
| `p71_fig9_ocr2.py` | 仅 OCR 读取 (a)(b) 轴标签 |
| `p71_fig9_strokes.py` | 枚举全部曲线对象（任意颜色） |
| `p71_fig9_lines.py` | 枚举 Fig.9 框内 line 对象 |
| `p71_fig9_crops.py` | 从 PDF 第 12 页渲染 (a)(b) 高分辨率裁剪图 |

### 3.3 Fig.8 / Fig.11 / Fig.12 数字化与比对（`p99_*`，5 个）

| 脚本 | 作用 |
| :--- | :--- |
| `p99_fig8_digitize_main.py` | **Fig.8 主数字化**（分组柱状图 4 场景 × 6 方案，PDF 第 12 页） |
| `p99_fig8_digitize.py` | Fig.8 数字化阶段 1（locate） |
| `p99_fig8_compare.py` | 【关键】论文 Fig.8 数字化值 vs 复现双轨全量对照 |
| `p99_fig1112_digitize.py` | Fig.11/12 完整数字化（轴标定 OCR + 双色曲线顶点提取） |
| `p99_fig1112_series.py` | 【关键】Fig.11/12 曲线序列化 + 图例识别 + 与复现对照 |

---

## 四、 历史演进排查与阶段性诊断探针 (Historical Forensic Probes)
*中间迭代排查特定假象、信道特性与结果漂移的一次性探针（保留作为实验记录）。*
*共 **20 个脚本**（`_p*` / `_r*` 下划线前缀 = 临时/内部探针），约 40 KB。*

> 下划线前缀（`_`）是**刻意约定**：表示"非核心、可弃、不进生产链"。
> 这些脚本同样被 `reproduction/assumptions.py` 按路径登记为证据来源，**不要移动或删除**。

### 4.1 校准/保真轨排查（`_p1xx`、`_probe`）

| 脚本 | 作用 |
| :--- | :--- |
| `_p100b_window_diagnostic.py` | 协调 p100 探针平滑 argmax 窗口 vs 仿真内部峰值窗口（发现 beta light 问题） |
| `_p101c_b1_report.py` | 报告 B1'（固定 harness、新状态）Fig.8 规范值 |
| `_probe_pathloss_check.py` | 实证 fidelity 轨 make_sim 后 path_loss_linear 是否一致为 d^-2 |
| `_smoke_gb_capacity.py` | 【关键】V0 前提冒烟：heavy 场景下 GB 轮询容量是否为绑定约束 |

### 4.2 Fig.9/10/11/12 结构探查（`_p99_*`、`_p71_*`）

| 脚本 | 作用 |
| :--- | :--- |
| `_p99_fig1112_curves.py` | 分析 Fig.11/12 曲线结构（颜色分组、点数、走向） |
| `_p99_fig1112_locate.py` | 定位 Fig.11/12（rewards 曲线图）的页码与结构 |
| `_p99_fig67_check.py` | 检查 fig6_7 与 fig8 内部一致性（曲线长度/均值/峰值/子帧数） |
| `_p99_legend.py` | OCR Fig.8 图例文字，确认 6 个方案排列顺序 |
| `_p99_legend2.py` | OCR Fig.8 图例整块（x 99-265, y 54-103） |
| `_p99_locate2.py` | Fig.8 图例二次定位 |
| `_p71_inspect.py` | Fig.9 快速结构检视 |

### 4.3 结果漂移与不变量验证（`_r1xx`、`_retrain`）

| 脚本 | 作用 |
| :--- | :--- |
| `_r101_fig5910_verify.py` | 验证 fig5/9/10 重跑（carry-forward 一致性） |
| `_r102_verify.py` | 【关键】R102 验证套件 V1（production fig6_7 poisson BIT-IDENTICAL） |
| `_r102_c4_verify.py` | R102 C4：混合 `--figures 6,7` 过程的组合不变性（BIT-IDENTICAL） |
| `_r102_fig7_drift.py` | R102 fig7 探针：fresh-seed poisson vs 登记值的漂移 |
| `_r114_compare_metrics.py` | R114：修复前 vs 修复后 Fig.6/7/8 关键指标对照 |
| `_r114_diff_agent.py` | R114：agent 轨差异对比 |
| `_r114_diff_fig1112.py` | R114：Fig.11/12 曲线差异对比 |
| `_retrain_compare.py` | R124 探针：重训后 Fig.8（calibration）vs 重训前备份 |
| `_retrain_compare_curves.py` | R124 探针 2：重训后 Fig.11/12 曲线 vs 重训前备份 |

---

## 五、 命名约定速查 (Naming Conventions)

| 前缀 | 含义 | 层级 |
| :--- | :--- | :--- |
| `p70_` / `p71_` / `p99_` | 原论文图表逆向工程（P = Paper digitization） | 历史证据 |
| `_p*` / `_r*` / `_retrain_*` / `_smoke_*` / `_probe_*` | 一次性内部探针（下划线 = 非生产） | 历史证据 |
| `r###_` | 登记轮次脚本（R 编号对应 `assumptions.py` 条目） | 生产/证据 |
| `perturb_*_gate.py` | 机制正交门禁（可重复回归） | **生产门禁** |
| `q1_*` | Q1 顶刊理论加固探针 | **生产** |
| `paper_*` | 论文图表生成 | **生产** |
| `verify_*` | 数值门禁 | **生产** |

---

## 六、 维护须知 (Maintenance)

1. **不要移动本目录下已登记的脚本**：`reproduction/assumptions.py` 按 `tools/xxx.py`
   路径引用它们作为证据溯源；且 45 个脚本依赖 `parents[1]` 定位项目根。
2. **新增脚本**请按上表约定命名；一次性探针加 `_` 前缀。
3. **本文件是索引**：新增/删除脚本后请同步更新对应小节。
