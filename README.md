# 5G-TSN上行链路联合流调度方案复现项目

> **文档注意 (2026-08-31 更新至 R145)**: 本 README 是项目入口与快速上手文档；历史版本评估报告与改进日志
> （2026-05/06 时代）已移入 `docs/history/`（见文末"文档索引"）。生产状态与裁定的唯一权威：
> - **配置与假设登记册**: `reproduction/assumptions.py`（R66→R144 全部条目，改动前必读）
> - **双轨声明与证据链**: `docs/dual_track_statement.md`（§2 当前两轨配置表、§5 残留清单、§7 数据溯源）
> - **会话交接**: `docs/handoff_*.md`
> 生产配置/代码/结果的任何改动必须先登记；默认不直接提交 git（等用户确认）。

> **新论文线状态（2026-09-04，模板 B 机理/边界论文）**: 投稿门禁与验收单 =
> `docs/TCCN_positive_contribution_standard.md`（v0.16，§15.5 十项：9 ☑ / 1 ☐
> 人类盲测）；正文工作台 = `docs/paper_manuscript_draft.md`（v3.7，含 §III-F
> 命题块 P1-P6 + R184 泛化门/R185 成员变更维护/R186 率域类分组惩罚与 §V-C
> R183 执行稳健性）；证据与判词路线图 = `docs/paper_innovation_roadmap.md`
> （rev18，R186）。正文数字对表（G0）= `python tools/verify_manuscript_numbers.py`
> （325 tokens 0 diffs）。一键复现整链 = `python tools/run_templateB_repro.py
> --fast`（33 步 PASS，含 r184-r186 门，smoke 自动备份/恢复官方 logs；`--list`
> 查看步骤）；复现时长表 = `python tools/repro_time_table.py` →
> `logs/repro_time_table.md`（25 行）。
> 运行环境版本锁见 `requirements.txt`。

## 论文信息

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

---

## 项目简介与当前状态

- **复现对象**: IEEE TCCN 2026 论文的 5G-TSN 上行链路联合流调度方案（GB 增强 MCG-GF-NOMA + CMA-PPO，AoS 增强 CQF）。
- **双轨策略**: 校准轨（calibration，工程最优实现）与忠实轨（fidelity，Algorithm 4 字面实现）。两轨物理配置已完全归一（R101），差异仅剩 RL 训练方法；每轮裁定在 `reproduction/assumptions.py` 登记。
- **生产状态**: `results/paper_figures_results.pkl`（R125 版）+ `models/` 8 个模型（R136 已补齐训练入口 torch seed，未来重训可逐位复现）。
- **verify 锚点**: BeL 13.09 PASS / BeH 110.56 PASS / PoL 7.19 PASS / PoH 47.29 WARN(+7.16pp)。
- **最近轮次**: R142（Fig.8 heavy 端到端 GB 增量压缩分解）、R143（SCG 时延记账语义 A/B）、R144（R74a 学习率机制全尺度 A/B——判据失败，队列关闭），全部只读探针、零生产改动。
- **一键复现**: `run_all.bat` / `run_all.sh`（Fig.5-12）。

---

## 项目结构

```
Uplink_5G_TSN/
├── README.md                        # 本文件（入口 + 快速上手）
├── ARCHIVE.md                       # 归档目录说明
├── requirements.txt                 # Python 依赖
├── run_all.bat / run_all.sh         # 一键运行脚本 (Fig.5-12)
├── .gitignore
│
├── # 核心代码
├── system_model_v3.py               # 系统模型 (SystemParameters, ChannelModel, Flow, SICDecoder)
├── mcg_gf_noma_v3.py                # GB增强MCG-GF-NOMA框架
├── cmappo_v3.py                     # CMA-PPO / CMA-DDQN 多智能体算法
├── simulation_v4.py                 # 主仿真系统 (TSNNetwork, AoS gate, CMAEnvironment)
├── train_cmappo_aligned.py          # CMA-PPO 对齐训练脚本
├── generate_paper_figures_v2.py     # 论文图表生成 (Fig.5-12)
├── verify_results.py                # 结果验证脚本 (verify 锚点)
│
├── # 复现模块
├── reproduction/
│   ├── assumptions.py               # 【权威】全部轮次裁定/假设登记册 (R66→R144)
│   ├── grids.py / scoring.py / diagnostics.py / results.py
│   ├── fig67.py / fig67_agent.py / fig910.py
│
├── # 文档
├── docs/
│   ├── dual_track_statement.md      # 【权威】双轨声明、残留清单、数据溯源
│   ├── handoff_*.md                 # 会话交接
│   └── history/                     # README 历史正文归档（评估报告/版本日志）
│
├── # 测试与探针
├── tests/                           # 单元测试 (48 OK)
├── tools/                           # 只读诊断/探针工具 (r1xx_*.py 为各轮证据)
│
├── # 产物目录 (gitignored, 可由代码重跑生成)
├── models/                          # 训练好的 .pt 模型 + metadata.json
├── results/                         # 仿真结果 (.pkl, backup_* 快照)
├── figures/ figures_fidelity/       # 图表 (.png)
├── logs/                            # 诊断 JSON/TXT 证据（tracked）
│
├── # 论文原文
├── paper.md                         # 论文 Markdown 版本
│
└── archive/                         # 历史脚本与论文原文
```

---

## 运行说明

### 环境要求

- Python >= 3.10（代码使用 PEP 604 `X | None` 类型语法）

```bash
pip install -r requirements.txt
```

### 一键复现与生成论文图表 (Fig.5-12)

```bash
# 完整复现 (Fig.5-12, 含 RL 训练, 耗时较长)
run_all.bat          # Windows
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

# CMA-PPO 训练（两轨 8 模型，R136 后逐位可复现）
python train_cmappo_aligned.py --episodes 300 --subframes 1000 --profile paper_public --seed 42 --fidelity-rl

# 测试单个模块
python system_model_v3.py
python mcg_gf_noma_v3.py
python cmappo_v3.py
```

### 敏感性扫描

```bash
python scan_path_loss_eta.py --etas 1.0-5.0:0.5 --num-subframes 120 --eval-runs 2 --output results/path_loss_eta_scan.json
python scan_5g_sensitivity.py --etas 1.0,2.0,4.0 --gb-polling-ctus 1-3:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1" --num-subframes 80 --eval-runs 1 --seed 42 --output results/5g_sensitivity_scan.json
python compare_fig67_profiles.py --profiles paper_public,ceiling_candidate --num-subframes 120 --eval-runs 2 --seed 42 --output results/fig67_profile_comparison.json
```

**双轨策略说明:**
- `paper_public`: 默认轨道，使用论文公开参数，并显式记录论文未公开的假设
- `ceiling_candidate`: 诊断轨道（历史），含合理假设上界

### 验证

```bash
python verify_results.py   # 校验 verify 锚点 (BeL/BeH/PoL/PoH)
```

---

## Git 与 GitHub 协作

- 当前主线分支: `main`（远程: https://github.com/pengk2281-blip/Uplink_5G_TSN.git，private）
- 提交纪律: 生产代码/结果改动先登记（`reproduction/assumptions.py` + `docs/dual_track_statement.md`），默认等用户确认后提交。
- 常用命令:

```bash
git status                # 查看修改
git diff                  # 查看具体改动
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
| `reproduction/assumptions.py` | **配置与假设登记册**：R66→R144 全部裁定、探针证据、未公开参数 |
| `docs/dual_track_statement.md` | **双轨声明**：当前两轨配置表、残留清单、数据溯源、轮次摘要 |
| `docs/handoff_*.md` | 会话交接（如 handoff_20260821.md） |
| `docs/history/README_legacy_assessments.md` | README 历史正文：复现评估报告与统一评分（2026-05/06，已过时） |
| `docs/history/README_legacy_version_logs.md` | README 历史正文：版本改进日志与 GPT 更新（2026-05/06，已过时） |
| `paper.md` | 论文 Markdown 原文 |
| `Table_III_参数表.md` / `.json` | 论文 Table III 完整参数文档/配置 |
