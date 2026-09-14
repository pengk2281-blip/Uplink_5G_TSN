# 5G-TSN 上行联合流调度：论文复现 + 混合流量确定性调度研究

> **文档注意 (2026-09-11 更新至通用一区顶刊就绪版 / rev22)**：本 README 是项目入口与快速上手文档。项目现含**两条线**：
> (A) **复现底座**——对下方 TCCN 论文 Fig.5–12 的高保真复现（calibration/fidelity 双轨）；
> (B) **新研究主线（通用 Q1 顶刊就绪，当前重点）**——混合周期—事件流量的"相位对齐坍缩"、双层确定性机制（无线侧 ABP/DBP 到达均衡、TSN 网关侧 f-EDF 鲜度批排序）与五大理论支柱（闭式碰撞解/琴生下界、网络演算 WCTT 常数与 SNC 尾部界、二分匹配对偶与容量证书、衰落+PCE 复合物理层容错、跨层大一统零信令 Pareto 占优）。
> 历史版本评估报告与改进日志（2026-05/06 时代）在 `docs/history/`。生产状态与裁定的唯一权威：
> - **配置与假设登记册**：`reproduction/assumptions.py`（R66→R193 全部条目，改动前必读）
> - **投稿正文（新主线）**：`docs/paper_manuscript_draft.md`（v4.1，五大理论支柱+五贡献完整版）
> - **理论基石推导全集**：`docs/Q1_theoretical_foundations.md`（闭式公式、网络演算卷积、拟阵交换论证）
> - **顶刊答辩与防御矩阵**：`docs/Q1_advancement_strategy_and_audit.md`（面向 JSAC/TWC/TII 的 Q&A 防守）
> - **证据路线图 / 红队问答**：`docs/paper_innovation_roadmap.md`（rev22）、`docs/paper_redteam_qa.md`
> - **工具脚本全景索引**：`tools/README.md`（180+ 工具脚本分类导航：核心生产、门禁、历史探针）
> - **开题/组会汇报材料**：`docs/thesis_proposal_v4_student_voice.md`（当前版）、`docs/5G_TSN_开题工作与原论文对比及组会答辩报告.md`；旧版 v1/v2/v3 在 `docs/history/`
>
> 生产配置/代码/结果的任何改动必须先登记；默认不直接提交 git（等用户确认）。

> **新论文线状态（2026-09-11，手稿 v4.1 / Q1 顶刊就绪）**：
> 1. **正文数字门禁（G0）**：`python tools/verify_manuscript_numbers.py`（443 tokens 0 diffs PASS）；
> 2. **五大理论支柱探针**：`python tools/q1_analytical_numerical_validation.py`（全量验证通过，数据落盘至 `logs/q1_analytical_numerical_validation.json`）；
> 3. **一键复现整链**：`python tools/run_templateB_repro.py --fast`（31 步 PASS，自动备份/恢复官方 logs；`--list` 查看步骤）；
> 4. **复现时长表**：`python tools/repro_time_table.py`；投稿门禁 G0–G10 自评全 PASS；
> 5. **材料一致性检查**：`docs/proposal_material_consistency_checklist.md`、外部新颖性论证 `docs/novelty_delta_literature_map.md`。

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
| 17 | **Switch flow number capacity $Q_{\mathrm{size}}$** | `3` | TSN 交换机端口转发队列容量 |
| 18 | **Subframe length in a episode $T_{\mathrm{sub}}$** | `1000` | 每个训练回合 (Episode) 包含的子帧数 |
| 19 | **Deadline of emergency stop flow** | `1 ms` | 紧急制动业务 (Emergency Stop) 端到端时延上限 |
| 20 | **Deadline of closed-loop control flow** | `2 ms` | 闭环控制业务 (Closed-loop Control) 端到端时延上限 |
| 21 | **Deadline of level alarm flow** | `5 ms` | 液位报警业务 (Level Alarm) 端到端时延上限 |

> 新主线在复现参数基础上新增：周期占比 φ∈{0,.25,.375,.5,.75,.875,1}、人口 10k/25k/50k、
> 期望守恒混合流生成器 `n=round(φ·λ0/0.62)`、CQF 鲜度窗口 W=2；完整登记见 `reproduction/assumptions.py`。

---

## 项目简介与当前状态

- **两条线**：
  - **(A) 复现底座**：IEEE TCCN 2026 的 GB 增强 MCG-GF-NOMA + CMA-PPO + AoS 增强 CQF；calibration
    （工程最优）与 fidelity（Algorithm 4 字面）双轨，R101 后物理配置完全归一，差异仅剩 RL 训练方法。
  - **(B) 新研究主线（模板 B）**：守恒/相位受控审计 → 相位对齐坍缩刻画 → 无线侧 **ABP/DBP** 确定性
    到达均衡（命题 P1–P6）→ TSN 网关 **f-EDF** 鲜度批排序（定理 1 最优 + 容量证书）→ 学习层有界
    边界与数据面/认知面解耦。
- **复现 verify 锚点**：BeL 13.09 PASS / BeH 110.56 PASS / PoL 7.19 PASS / PoH 47.29 WARN(+7.16pp，
  定位为"复现的 GB 更有效"方向性偏差)。
- **新主线关键结果（守恒口径 e2e，5-seed 配对 CI）**：φ=1 对齐坍缩 −68.1%/−77.3%（Beta/Poisson）；
  ABP 达随机扩散上界、优于类分组与专用授权；f-EDF 40/40 与离线最优逐位相等、时效淘汰降约 71%；
  两层组合修复 **+87.6%/+75.9%**；学习层增量 ≤+4.3%（纯周期 Poisson 转负 −12.4%），故降级为消融。
- **生产状态**：`models/` 顶层 2 个主模型（+ `backup_*` 历史回滚快照）；证据 JSON 在 `logs/`（入库），
  大产物（.pt/.pkl/图）按 `.gitignore` 由代码重跑生成。
- **最近轮次**：R190（f-EDF 定理与容量证书）、R192（竞争侧普查器 0 误报/漏报）、R193（观测污染鲁棒性）。

---

## 项目结构

```
Uplink_5G_TSN/
├── README.md                        # 本文件（入口 + 快速上手）
├── ARCHIVE.md / GEMINI.md           # 归档说明 / 工作准则
├── requirements.txt                 # 核心运行时依赖（锁版本；工具期依赖见该文件注释）
├── run_all.bat / run_all.sh         # 复现线一键脚本 (Fig.5-12)
├── run_templateB_repro.bat          # 新主线一键复现（等价 python tools/run_templateB_repro.py）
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
├── reproduction/                    # 复现/新主线共享模块
│   ├── assumptions.py               # 【权威】全部轮次裁定/假设登记册 (R66→R193)
│   ├── periodic_mechanism.py        # 新主线：ABP/DBP/f-EDF 等周期机制
│   ├── grids.py / scoring.py / diagnostics.py / results.py
│   └── fig67.py / fig67_agent.py / fig910.py
│
├── docs/                            # 文档（正文/标准/路线图/红队/开题/交接/history）
│   ├── paper_manuscript_draft.md    # 【新主线投稿正文 v4.0】
│   ├── TCCN_positive_contribution_standard.md  # 投稿门禁与贡献标准
│   ├── paper_innovation_roadmap.md / paper_redteam_qa.md
│   ├── thesis_proposal_v4_student_voice.md  # 【开题报告·当前版】 + 5G_TSN_开题…组会答辩报告.md
│   ├── novelty_delta_literature_map.md / proposal_material_consistency_checklist.md
│   ├── dual_track_statement.md / handoff_*.md / history/  # history/ 存 v1/v2/v3 等过期版本
│
├── tests/                           # 单元测试（对已归档模块 skipUnless 优雅跳过）
├── tools/                           # 只读诊断/探针/一键链 (p*/r*/perturb_*/run_templateB_repro.py)
│
├── models/                          # 训练 .pt（gitignored）+ backup_* 回滚快照
├── results/                         # 仿真产物（gitignored，重跑生成）
├── figures/                         # 图表（gitignored）
├── logs/                            # 诊断 JSON/TXT 证据（tracked）；backup_repro_* 本地备份（ignored）
├── paper.md / *.pdf                 # 【论文原文】复现对象全文（Markdown 提取稿 + 原始 PDF）
└── archive/                         # 历史脚本 (archive/scripts) 与论文版本 (archive/paper_versions)
```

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
  核心仿真与新主线一键链**不需要**它们，不装不影响主流程。

### 新研究主线一键复现（当前重点，模板 B）

```bash
python tools/run_templateB_repro.py --fast   # 31 步整链（smoke，自动备份/恢复 logs）
python tools/run_templateB_repro.py --list   # 查看全部步骤
python tools/verify_manuscript_numbers.py    # 正文数字对表（G0，应 0 diff）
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
python verify_results.py              # 复现锚点 (BeL/BeH/PoL/PoH)
python tools/verify_manuscript_numbers.py   # 新主线正文数字对表（G0）
python -m unittest discover -s tests       # 单元测试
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
| `reproduction/assumptions.py` | **配置与假设登记册**：R66→R193 全部裁定、探针证据、未公开参数 |
| `docs/paper_manuscript_draft.md` | **新主线投稿正文 v4.0**（六贡献：现象→ABP/DBP→f-EDF→学习边界→方法学→认知） |
| `docs/TCCN_positive_contribution_standard.md` | 正贡献标准、G0–G10 投稿门禁、审稿红队预判 |
| `docs/paper_innovation_roadmap.md` | 证据与判词路线图（rev 迭代记录） |
| `docs/paper_redteam_qa.md` | 审稿人 Q&A 与反例预案 |
| `docs/novelty_delta_literature_map.md` | ABP/f-EDF 外部最近邻文献与新颖性 delta（NX1–NX17） |
| `docs/thesis_proposal_v4_student_voice.md` | **学位论文开题报告（当前唯一有效版 v4）**；v1/v2/v3 已归档至 `docs/history/` |
| `docs/5G_TSN_开题工作与原论文对比及组会答辩报告.md` | 组会 3 分钟讲稿/对比/Q&A（空白→机制叙事） |
| `docs/proposal_material_consistency_checklist.md` | 开题材料旧→新一致性清单 |
| `docs/project_health_review_20260910.md` | 工程健康排查与优化清单 |
| `docs/dual_track_statement.md` | 复现线双轨声明、残留清单、数据溯源 |
| `docs/handoff_*.md` | 会话交接（如 handoff_20260821.md） |
| `docs/fedf_optimality_R190.md` / `gb_edf_scheduling_R188.md` / `wctt_bound_derivation_R187.md` | f-EDF 最优性 / GB-EDF 调度 / WCTT 界推导专题 |
| `docs/history/` | README 历史正文：早期评估报告与版本日志（2026-05/06，已过时） |
| `paper.md` / 根目录 `*.pdf` | **【论文原文】复现对象全文**（Markdown 提取稿 + 原始 PDF；非本项目手稿，勿与 `docs/paper_manuscript_draft.md` 混淆） |
| `Table_III_参数表.md` / `.json` | 论文 Table III 完整参数文档/配置 |
