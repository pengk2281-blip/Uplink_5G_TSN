# 5G-TSN 上行联合流调度：论文复现 + 混合流量确定性调度研究

> **文档注意（2026-09-17 更新）**：本 README 是项目入口与快速上手文档。项目现含**三条线**：
> **(A) 复现底座**——对下方 TCCN 论文 Fig.5–12 的复现（calibration / fidelity 双轨）；
> **(B) 手稿线（投稿正文，v4.1）**——确定性到达均衡（ABP/DBP）＋ TSN 网关鲜度批排序（f-EDF）
> ＋ 五大理论支柱（闭式碰撞解与琴生下界、网络演算 WCTT 与 SNC 尾部界、二分匹配对偶与容量证书、
> 衰落+PCE 复合物理层容错、跨层零信令 Pareto 占优）；
> **(C) 开题线（学位论文开题，v8）**——**工业周期＋事件混合流负载扩展** ＋
> **内容一：虚拟队列引导的学习型决策**（Q1）＋ **内容二：网关侧时效感知批排序**（Q2）＋
> **内容三：分层协同、信息代价与适用边界**（Q3），四件套见 `开题汇报/`。
>
> ⚠️ **两条线目前方向不同，勿混用**：手稿线的主线机制是**确定性均衡规则**（ABP/DBP，全文 `ABP` 出现 100+ 次），
> 开题线的主线机制是**虚拟队列引导的学习型决策**（手稿中 `虚拟队列`/`强化学习` 均 0 次）。
> 两者**共享复现底座与实验口径**，但**主线机制尚未统一**。引用材料时务必看清是"手稿"还是"开题"。
>
> **权威来源（生产状态与裁定的唯一依据）**：
> - **配置与假设登记册**：`reproduction/assumptions.py`（**R15→R222** 全部条目，改动前必读）
> - **手稿线正文**：`docs/paper_manuscript_draft.md`（**v4.1**，五大理论支柱完整版）
> - **开题线报告（当前唯一有效版）**：`docs/thesis_proposal_v8_mechanism_rl.md`
> - **开题线四件套**：`开题汇报/`（报告 v8 ｜ PPT ｜ 讲稿 ｜ 答辩分析材料，四者口径必须同步）
> - **理论基石推导全集**：`docs/Q1_theoretical_foundations.md`
> - **顶刊答辩与防御矩阵**：`docs/Q1_advancement_strategy_and_audit.md`
> - **工具脚本全景索引**：`tools/README.md`
>
> 生产配置/代码/结果的任何改动必须先登记；默认不直接提交 git（等用户确认）。

> **当前状态速览（2026-09-17）**：
> 1. **正文数字门禁（G0）**：`python tools/verify_manuscript_numbers.py`（**570 tokens / 0 diffs PASS**，2026-09-16 实跑）；
> 2. **一键复现整链**：`python tools/run_templateB_repro.py --fast`（自动备份/恢复官方 logs；`--list` 查看步骤）；
> 3. **五大理论支柱探针**：`python tools/q1_analytical_numerical_validation.py`；
> 4. **开题线材料重建**（改完必须重建，源与产物同处 `开题汇报/` 且受版本控制）：
>    - PPT：`python 开题汇报/gen_8s.py` → `slides8s/*.slide`，再用 **slidep** 逐页 `upsert-dsl` 写入 `开题汇报_八节式.pptx`；
>    - 答辩分析材料：`python 开题汇报/build_report2.py` → **必跑** `python 开题汇报/check_report.py` 校验；
>    - 讲稿与开题报告为纯文本，直接改。
> 5. **材料一致性检查**：`docs/proposal_material_consistency_checklist.md`；外部新颖性论证 `docs/novelty_delta_literature_map.md`。

## 论文信息（复现对象）

**标题**: A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems

**期刊**: IEEE Transactions on Cognitive Communications and Networking, Volume 12, 2026

**DOI**: 10.1109/TCCN.2025.3583193

---

## 📌 论文仿真参数表 (Table Ⅲ Simulation Parameters)

> 完整参数文档与程序配置文件见：
> - 📄 Markdown/LaTeX/CSV 完整文档：[`Table_III_参数表.md`](Table_III_参数表.md)
> - ⚙️ 结构化 JSON 配置文件：[`Table_III_参数表.json`](Table_III_参数表.json)

| # | Parameter (参数名称与数学符号) | Value (数值与单位) | 中文物理/系统含义说明 |
| :-: | :--- | :---: | :--- |
| 1 | **The number of devices $M$** | `10000, 50000` | 仿真终端设备总数（轻载 $10000$ / 重载 $50000$） |
| 2 | **Wireless bandwidth of subcarrier** | `60 kHz` | 子载波无线带宽 ($\Delta f = 15 \times 2^\mu\text{ kHz}$) |
| 3 | **The number of RBs** | `4` | 频域资源块 (Resource Blocks) 数量 |
| 4 | **The number of CTUs** | `64` | 竞争传输单元 (Contention Transmission Units) 总数 |
| 5 | **The transmitting power of each device $P$** | `23 dBm` | 每个终端的发射功率 (约 $200\text{ mW}$) |
| 6 | **Noise power $N_0$** | `-132 dBm` | 背景热噪声功率谱密度总功率 |
| 7 | **Path-loss parameter $\eta$** | `4` | 路径损耗指数 (Path-loss exponent) |
| 8 | **Distance to the BS $d$** | `0-1000 m` | 设备至基站的拓扑分布距离区间 |
| 9 | **Numerology factor $\mu$** | `2` | 5G NR Numerology 参数 ($\mu=2$ 对应 $\Delta f=60\text{ kHz}$) |
| 10 | **Slot number in a subframe** | `8` | 单个子帧内的时隙数 ($2^\mu \times 2 = 8$) |
| 11 | **Subframe duration** | `1 ms` | 单个子帧时长 |
| 12 | **SINR decoding threshold $\gamma_{\mathrm{th}}$** | `-3 dB` | 信号与干噪比 (SINR) 成功解调门限 |
| 13 | **The set of start offset** | `\{1, 2, 3, 4\}` | 起始时隙偏移候选集合 |
| 14 | **Learning rate** | `0.001` | 强化学习学习率 ($\alpha = 10^{-3}$) |
| 15 | **Discount factor $\xi$** | `0.9` | 强化学习折扣因子 |
| 16 | **PPO clip parameter $\epsilon$** | `0.1` | PPO 策略裁剪截断参数 |
| 17 | **Switch flow number capacity $Q_{\mathrm{size}}$** | `3` | TSN 交换机端口转发队列容量（网关出口单链路 ⇒ multiplier = 1） |
| 18 | **Subframe length in a episode $T_{\mathrm{sub}}$** | `1000` | 每个训练回合 (Episode) 包含的子帧数 |
| 19 | **Deadline of emergency stop flow** | `1 ms` | 紧急制动业务 (Emergency Stop) 端到端时延上限 |
| 20 | **Deadline of closed-loop control flow** | `2 ms` | 闭环控制业务 (Closed-loop Control) 端到端时延上限 |
| 21 | **Deadline of level alarm flow** | `5 ms` | 液位报警业务 (Level Alarm) 端到端时延上限 |

> 新主线在复现参数基础上新增：周期占比 φ ∈ {0, .25, .375, .5, .75, .875, 1}、人口 10k/25k/50k、
> 期望守恒混合流生成器 `n = round(φ·λ0/0.62)`、CQF 鲜度窗口 W = 2；完整登记见 `reproduction/assumptions.py`。

---

## 项目简介与当前状态

- **三条线**：
  - **(A) 复现底座**：IEEE TCCN 2026 的 GB 增强 MCG-GF-NOMA + CMA-PPO + AoS 增强 CQF；calibration
    （工程最优）与 fidelity（Algorithm 4 字面）双轨，R101 后物理配置完全归一，差异仅剩 RL 训练方法。
  - **(B) 手稿线（投稿正文 v4.1，`docs/paper_manuscript_draft.md`）**：守恒/相位受控审计 → 相位对齐坍缩刻画
    → 无线侧 **ABP/DBP** 确定性到达均衡（命题 P1–P9）→ TSN 网关 **f-EDF** 鲜度批排序（定理 1 最优 + 容量证书）
    → 学习层有界边界与数据面/认知面解耦。
  - **(C) 开题线（学位论文开题 v8，`docs/thesis_proposal_v8_mechanism_rl.md`）**：
    **一次扩展 ＋ 三项内容**——扩展＝工业周期＋事件混合流负载模型（前提，非研究内容）；
    内容一＝虚拟队列引导的学习型决策（POMDP 形式化 → **虚拟网关影子队列** → 奖励信号注入 → 训练回路改造），
    交付**成立条件与失效条件**；内容二＝网关侧时效感知批排序（二分图最大权匹配最优性 ＋ 与策略无关的残余上界）；
    内容三＝分层协同、**信息代价逐级对照**与**可代入自测的适用边界**。
    口径纪律：**开题材料不陈述任何数值结果**，前期探针只作范围声明。
- **复现 verify 锚点**：BeL 13.09 PASS / BeH 110.56 PASS / PoL 7.19 PASS / PoH 47.29 WARN(+7.16pp，
  定位为"复现的 GB 更有效"方向性偏差)。
- **手稿线关键结果（守恒口径 e2e，5-seed 配对 CI）**：φ=1 对齐坍缩 −68.1%/−77.3%（Beta/Poisson）；
  ABP 达随机扩散上界、优于类分组与专用授权；f-EDF 40/40 与离线最优逐位相等、时效淘汰降约 71%；
  两层组合修复 **+87.6%/+75.9%**；学习层增量 ≤+4.3%（纯周期 Poisson 转负 −12.4%），故降级为消融。
- **生产状态**：`models/` 顶层 2 个主模型（+ `backup_*` 历史回滚快照）；证据 JSON 在 `logs/`（入库），
  大产物（.pt/.pkl/图）按 `.gitignore` 由代码重跑生成。
- **最近轮次**：R190（f-EDF 定理与容量证书）、R192（竞争侧普查器 0 误报/漏报）、R193（观测污染鲁棒性）、
  R221/R222（机理注入 RL 预注册探针，**仅作开题线 §6.5 的范围声明**）。

---

## 项目结构

```
Uplink_5G_TSN/
├── README.md                        # 本文件（入口 + 快速上手）
├── ARCHIVE.md / GEMINI.md           # 归档说明 / 工作准则
├── requirements.txt                 # 核心运行时依赖（锁版本；工具期依赖见该文件注释）
├── run_all.bat / run_all.sh         # 复现线一键脚本 (Fig.5-12)
├── run_templateB_repro.bat          # 新主线一键复现（等价 python tools/run_templateB_repro.py）
├── run_full_repro_r66.bat           # 早期轮次专用复现脚本（R66 / R71 / R76b 三个历史批处理）
├── run_r71_adoption.bat
├── run_r76b_retrain.bat
├── .gitignore
│
├── # 核心代码（复现底座，新主线在其上做扰动/机制）
├── system_model_v3.py               # 系统模型 (SystemParameters, ChannelModel, Flow, SICDecoder)
├── mcg_gf_noma_v3.py                # GB增强MCG-GF-NOMA框架
├── cmappo_v3.py                     # CMA-PPO / CMA-DDQN 多智能体算法
├── simulation_v4.py                 # 主仿真系统 (TSNNetwork, AoS gate, CMAEnvironment)
├── train_cmappo_aligned.py          # CMA-PPO 对齐训练脚本
├── generate_paper_figures_v2.py     # 复现线论文图表生成 (Fig.5-12)
├── verify_results.py                # 复现锚点校验 (BeL/BeH/PoL/PoH)
│
├── reproduction/                    # 复现/两条新线共享模块
│   ├── assumptions.py               # 【权威】全部轮次裁定/假设登记册 (R15→R222)
│   ├── periodic_mechanism.py        # 手稿线：ABP/DBP/f-EDF 等周期机制
│   ├── grids.py / scoring.py / diagnostics.py / results.py
│   └── fig67.py / fig67_agent.py / fig910.py
│
├── docs/                            # 文档（手稿/标准/路线图/红队/开题/交接/history）
│   ├── paper_manuscript_draft.md    # 【手稿线正文 v4.1】
│   ├── thesis_proposal_v8_mechanism_rl.md   # 【开题报告·当前唯一有效版 v8】
│   ├── thesis_proposal_mechanism_informed_rl_narrative.md  # 开题方向的设计白皮书（含探针数据，非交付物）
│   ├── proposal_stage_boundary_and_polish.md / proposal_further_improvements.md
│   ├── proposal_gap_closure_status.md / proposal_materials_sync_audit.md
│   ├── proposal_material_consistency_checklist.md
│   ├── TCCN_positive_contribution_standard.md
│   ├── paper_innovation_roadmap.md / paper_redteam_qa.md
│   ├── novelty_delta_literature_map.md
│   ├── dual_track_statement.md / handoff_*.md
│   ├── 5G_TSN_开题工作与原论文对比及组会答辩报告.md
│   ├── thesis_proposal_v4…v7 / history/     # 开题旧版与历史正文（v4 *student_voice* 已非当前版）
│
├── 开题汇报/                        # 【开题线四件套】源与产物同处此目录并受版本控制
│   ├── 开题汇报_八节式.pptx          # 20 页答辩 PPT（产物）
│   ├── gen_8s.py + slides8s/         #   其生成器与页面源
│   ├── 讲稿_八节式_20页.md            # 20 页逐页口头讲稿（每页含「本页作用」）
│   ├── 答辩知识分析报告.html          # 答辩知识点分析材料（产物）
│   ├── build_report2.py + report_src/ + check_report.py   # 其重建脚本、分片源与结构校验
│   ├── 现状_单段与串联定位.md / 现状文献_已核验题录.md
│   ├── ICCC 2025 原文 PDF
│   └── 旧版_局部信息约束方向_备份/     # 上一方向开题材料的完整备份（gitignored）
│
├── tests/                           # 单元测试（对已归档模块 skipUnless 优雅跳过）
├── tools/                           # 只读诊断/探针/一键链 (p*/r*/perturb_*/run_templateB_repro.py)
│
├── models/                          # 训练 .pt（gitignored）+ backup_* 回滚快照
├── results/ / figures/ / output/    # 仿真产物与图表（gitignored，重跑生成）
├── logs/                            # 诊断 JSON/TXT 证据（tracked）；backup_repro_* 本地备份（ignored）
├── paper.md                         # 【论文原文】复现对象全文提取稿（2583 行）
├── 开题报告_已过时_v2口径_以v8为准.docx   # 早期开题报告（v2 口径），文件名已标注过时
└── archive/                         # 历史脚本 (archive/scripts) 与论文版本 (archive/paper_versions)
```

> ⚠️ **原论文 PDF 归属 `archive/paper_versions/`（共 5 份），仓库根目录不放 PDF**——
> 约 40 个 `tools/p70_*/p71_*/p99_*` 脚本按该路径取文件。

---

## 运行说明

### 环境要求

> **本机现成环境（2026-09-11 登记）**：本机直接可用
> `C:\Users\KPP\miniconda3\envs\myenv\python.exe`（Python 3.10.20 / numpy 2.2.6 /
> scipy 1.15.3 / matplotlib 3.10.9 / torch 2.13.0**+cpu**）。
> 早期文档引用的 `E:/miniconda` 是**项目初始开发机**的路径，本机已不存在，勿照抄。
> 注意 myenv 与 `requirements.txt` 锁文件存在差异（CPU 版 torch、py3.10 vs 锁定的
> cu124/py3.11）——仅影响是否用 GPU，不影响本机门禁复跑。

- **推荐 Python 3.11.x**（锁版本验证于 3.11.14）；3.12 可用；**不要用 3.14**（torch cu124 无对应 wheel）。
  代码使用 PEP 604 `X | None` 类型语法，故最低 3.10。
- 建议先建独立环境：`python -m venv .venv`（或 `conda create -n tssn python=3.11`）后激活。
- **torch 是 cu124 构建，必须先从 PyTorch cu124 索引安装**（直接 `pip install -r requirements.txt`
  会因 `+cu124` 本地版本标签找不到包）：

```bash
# 1) 先装 CUDA12.4 版 torch（无 NVIDIA GPU 可改用 cpu 索引）
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# 2) 再装其余锁版本依赖
pip install -r requirements.txt
```

- **工具期（可选）依赖**：`tools/p70-p99` 的论文图表数字化脚本额外需要
  `pdfplumber pypdfium2 pillow pytesseract`（pytesseract 还需系统安装 Tesseract-OCR）；
  核心仿真与一键链**不需要**它们，不装不影响主流程。

### 手稿线一键复现（模板 B）

```bash
python tools/run_templateB_repro.py --fast   # 整链（smoke，自动备份/恢复 logs）
python tools/run_templateB_repro.py --list   # 查看全部步骤
python tools/verify_manuscript_numbers.py    # 正文数字对表（G0，应 0 diff）
```

### 开题线材料重建（**改完必须重建**）

```bash
# PPT：先用生成器产出页面源，再用 slidep 逐页写入 pptx（upsert 失败不报错 → 必须逐页校验）
python 开题汇报/gen_8s.py
#   然后对 slides8s/01.slide … 20.slide 逐页执行（--page-index N-1 显式落位）：
#   node <…>/@tencent/slidep/dist/slidep.js upsert-dsl 开题汇报/开题汇报_八节式.pptx \
#        --dsl-file 开题汇报/slides8s/NN.slide --page-index N-1
#   ⚠️ lint 检查的是 .slide 源，不是 pptx 内容 —— 每次写完要读回 ppt/slides/slideN.xml 校验特征串

# 答辩分析材料：重建后必跑结构校验（标签配对 / 锚点 / 问答编号与重复 / 黑话 / 过时引用）
python 开题汇报/build_report2.py
python 开题汇报/check_report.py

# 讲稿与开题报告为纯文本，直接编辑：
#   开题汇报/讲稿_八节式_20页.md ／ docs/thesis_proposal_v8_mechanism_rl.md
```

### 复现线：一键生成论文图表 (Fig.5-12)

```bash
# 完整复现 (Fig.5-12, 含 RL 训练, 耗时较长)
run_all.bat          # Windows（默认 calibration；run_all.bat fidelity 走忠实轨）
./run_all.sh         # Linux/macOS

# 仅生成图表 (复用已训练模型/pkl)
python generate_paper_figures_v2.py
```

**图表说明:**

| 图号 | 内容 | 数据来源 |
|------|------|---------|
| Fig.5 | 到达流分布 (Beta vs Poisson) | `FlowGenerator`, 10000 设备, 1000 子帧 |
| Fig.6/7 | 5G 侧成功数 (Beta/Poisson, 3方案×2场景) | `run_5g_side_comparison` |
| Fig.8 | 5G-TSN E2E 柱状图 (6方案×4场景) | `run_fig8_schemes` + 理论TSN延迟 |
| Fig.9/10 | TSN 注入成功数 / 平均延迟与利用率 | `_simulate_tsn_scheduler`, 10 组注入量 |
| Fig.11/12 | RL 收敛曲线 (Light/Heavy, CMA-PPO vs CMA-DDQN) | `run_cma_ppo_training`, 300 episodes |

**Fig.9/10 关键假设:** 流混合比例 cl_la=60/40、es_cl=80/20（论文未公开，已登记）；es_cl 分时策略（闭环前半时隙、紧急后半时隙）；CQF 对齐延迟 `T_frame // 4 = 2` slots。

### 单模块运行

```bash
# 5G侧仿真 / TSN侧仿真 / 快速测试
python simulation_v4.py --num_devices 10000 --num_subframes 1000 --mode 5g_only
python simulation_v4.py --mode tsn_only
python simulation_v4.py --mode quick

# CMA-PPO 训练（两轨模型，R136 后逐位可复现）
python train_cmappo_aligned.py --episodes 300 --subframes 1000 --profile paper_public --seed 42 --fidelity-rl

# 模块自检
python system_model_v3.py
python mcg_gf_noma_v3.py
python cmappo_v3.py
```

### 敏感性扫描（注意：脚本已归档）

`scan_path_loss_eta.py / scan_5g_sensitivity.py / compare_fig67_profiles.py` 已在项目清理时
移入 **`archive/scripts/`**（根目录不再有，直接按旧命令运行会报"找不到文件"）。如需重跑，
把 `archive/scripts` 加入 `PYTHONPATH` 或从该目录运行；对应测试在 `tests/` 中以
`skipUnless` 在模块不可用时自动跳过。

### 验证

```bash
python verify_results.py                    # 复现锚点 (BeL/BeH/PoL/PoH)
python tools/verify_manuscript_numbers.py   # 手稿线正文数字对表（G0）
python 开题汇报/check_report.py              # 开题线答辩材料结构校验
python -m unittest discover -s tests        # 单元测试
```

---

## Git 与 GitHub 协作

- 当前主线分支: `main`（远程: https://github.com/pengk2281-blip/Uplink_5G_TSN.git，private）
- 提交纪律: 生产代码/结果改动先登记（`reproduction/assumptions.py` + 对应 docs），默认等用户确认后提交。
- 常用命令:

```bash
git status                # 查看修改
git diff                  # 查看具体修改
git add <files>           # 暂存
git commit -m "Rxxx: ..." # 提交（描述性中文信息）
git push                  # 推送到 GitHub
git pull --rebase         # 多机协作时先拉取
```

- 大文件（`*.pt`/`*.pkl`/`*.log`/`figures*/`/`results/*.json`）不入库，另一台电脑 clone 后按本 README 重跑生成。

---

## 文档索引

| 文档 | 内容 |
|------|------|
| `reproduction/assumptions.py` | **配置与假设登记册**：R15→R222 全部裁定、探针证据、未公开参数 |
| `docs/paper_manuscript_draft.md` | **手稿线投稿正文 v4.1**（现象→ABP/DBP→f-EDF→学习边界→方法学→认知） |
| `docs/thesis_proposal_v8_mechanism_rl.md` | **学位论文开题报告（当前唯一有效版 v8）**：一次扩展 ＋ 三项内容（Q1–Q3） |
| `开题汇报/开题汇报_八节式.pptx` | **开题答辩 PPT（20 页）**；源：`gen_8s.py` ＋ `slides8s/` |
| `开题汇报/讲稿_八节式_20页.md` | **开题逐页口头讲稿**（每页含「本页作用」与过渡句） |
| `开题汇报/答辩知识分析报告.html` | **答辩知识点分析材料**；源：`build_report2.py` ＋ `report_src/`；校验：`check_report.py` |
| `docs/thesis_proposal_mechanism_informed_rl_narrative.md` | 开题方向的设计白皮书（**含探针数据，不是交付物**） |
| `docs/proposal_stage_boundary_and_polish.md` | 开题阶段边界与视角泄漏审计（过程文档） |
| `docs/proposal_further_improvements.md` / `proposal_gap_closure_status.md` | 开题还缺什么 / 薄弱项闭合状态（过程文档） |
| `docs/proposal_material_consistency_checklist.md` | 开题材料一致性清单 |
| `docs/TCCN_positive_contribution_standard.md` | 正贡献标准、G0–G10 投稿门禁、审稿红队预判 |
| `docs/paper_innovation_roadmap.md` / `docs/paper_redteam_qa.md` | 证据与判词路线图 / 审稿人 Q&A 与反例预案 |
| `docs/novelty_delta_literature_map.md` | ABP/f-EDF 外部最近邻文献与新颖性 delta（NX1–NX17） |
| `docs/5G_TSN_开题工作与原论文对比及组会答辩报告.md` | 组会对比与 Q&A（**仍为旧口径，待同步 v8**） |
| `docs/thesis_proposal_v4…v7*.md` | 开题旧版（v4/v5/v6/v7）；`docs/history/` 存更早版本 |
| `docs/dual_track_statement.md` | 复现线双轨声明、残留清单、数据溯源 |
| `docs/fedf_optimality_R190.md` / `gb_edf_scheduling_R188.md` / `wctt_bound_derivation_R187.md` | f-EDF 最优性 / GB-EDF 调度 / WCTT 界推导专题 |
| `tools/README.md` | 工具脚本全景索引（核心生产、门禁、历史探针） |
| `paper.md` | **【论文原文】复现对象全文提取稿**（2583 行；非本项目手稿，勿与 `docs/paper_manuscript_draft.md` 混淆） |
| `archive/paper_versions/` | 原论文 PDF 各版本（**根目录不放 PDF**） |
| `Table_III_参数表.md` / `.json` | 论文 Table III 完整参数文档/配置 |
| `开题报告_已过时_v2口径_以v8为准.docx` | 早期开题报告（v2 口径，**已过时；当前以 v8 为准**） |
