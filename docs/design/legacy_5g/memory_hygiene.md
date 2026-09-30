# 记忆卫生登记表（负向记忆 / 已推翻结论一览）

- 日期：2026-08-22（R73 建立）
- 目的：**任何会话/工具在判断当前配置与结论前，先对照本表**。下表列出历史上在错误前提
  下写入、或已被后续证据推翻/超越的"记忆"。它们仍保留在仓库中作为证据链，但**其结论
  已失效**，不得作为决策依据。
- 权威文件（正面记忆）：`reproduction/assumptions.py`（登记册）、`docs/design/legacy_5g/dual_track_statement.md`
  （双轨声明）、`docs/reports/legacy_5g/handoff_20260821.md`（+R71-R78 增补）。

## 一、已推翻的诊断结论（证据链保留，结论失效）

| # | 失效结论（原命题） | 推翻证据 | 现行结论 |
| --- | --- | --- | --- |
| 1 | "复现的 Beta/Poisson 曲线与论文系统性互换"（P73-P78，2026-08-19 前） | `archive/legacy_5g/tools/p83_fig9_dash_patterns.py` + `p84_fig9_all_objects.py`（矢量虚线模式）+ `p86_fig9_legend_hires.py`（图例目视） | 问题在**数字化参考的标签**（Beta=实线、Poisson=虚线）；复现 `_arrival_counts` 从未错。登记于 R69 |
| 2 | "Fig.10(c) 缓降需未公开 aos 尾部分布才能复现，stratified_with_tail 候选不采纳"（P88，2026-08-20） | `archive/legacy_5g/tools/p89_fig10c_tail_calibration.py`（解析标定尾部，fig10c 1.45→0.46pp，其余面板 ≤0.04） | R70 采纳解析标定两带尾部为生产默认（`fig910_aos_tail`）。P88 的"不采纳"仅适用于其当时的单带候选 |
| 3 | p75/p76/p79/p80 的"Fig.5 数字化"数据 | `archive/legacy_5g/tools/p94_fig5_arrival_calibration.py`（page-11 布局重判） | 那批曲线实为 **Fig.6 的 (a)/(b) 面板**（右栏 y69-124）。真实 Fig.5（左栏 y134-182）由 p94 数字化。相关 logs 数据对 Fig.6 有效，但**不可用作 Fig.5 证据** |
| 4 | "路径损耗指数改动无效果（可疑）"（外部 project_memory Round 61 H2） | R68d 根因：设备 path_loss 在 `make_sim` 构造期烘焙，事后赋值从不生效 | 已修复（`_set_fidelity_params` 漂移记录）。此后任何"改路径损耗参数"的实验必须穿线到构造期 |
| 5 | "light 场景必须保留 'all' GB 过滤器（collision_only 使 BeL 从 +6.4% 恶化到 −44.3%）"（外部 project_memory，≤2026-08-01） | `archive/legacy_5g/tools/p54_gbfail_filter_ab.py` 3-runs + 10-runs 复核（统一字面物理） | R68e 采纳 collision_only 为忠实轨默认（NormL1 −61%，L2151-2154 机制原文）。旧结论产生于 partial_sic 时代的混杂物理 |
| 6 | "当前生产配置 = R59：partial_sic 0.85/0.80"（外部 project_memory） | `artifacts/legacy_5g/logs/b4_beh_diagnosis.json`（GB 成功率密度倒置）+ Algorithm 2 字面 | R68 起两轨均 full_sic |
| 7 | "eta 未公开，登记读法 eta=2 in L^η→d⁻⁴"（assumptions 历史 evidence，R43/R44） | Table III（R71 回收）：η=4 公开 | d⁻⁴ 为论文公开值；`unpublished_assumptions` 已清空该词；`paper_fspl`（d⁻²）正式排除 |
| 8 | "BeL 过冲 = Beta 峰窗碰撞集中，待下轮排查"（R68E queue 项） | `archive/legacy_5g/tools/p94_fig5_arrival_calibration.py`：论文自己的 Fig.5 显示 Beta 峰 ≈1.7× Poisson 水平（数字化），与复现模型（2.08×）同量级 | 到达模型忠实；论文 L2151-2154 "碰撞 Poisson 更常见"与其自己的 Fig.5 矛盾——登记为**论文内部张力**，BeL 残留重归类论文侧（§5 条目 9） |
| 9 | R66 "Fig.8 过冲与 BeH 欠冲同源" 假设 | R67 修复（网关乘数 mult=1） | 已废弃（BeH 是 5G 侧指标，与 TSN 网关无关）——原文档已标注，此处汇总 |
| 10 | README（2026-07-22 注）所列"当前事实"：track='agent' 默认、Fig.10=psfp_metered、polling 回退等 | R68b（queue_occupied）、R68e（fig67_track=static） | README 头部已重写为权威指引（R73）；正文仅作历史 |

## 二、权威源层级（判断配置时只看这些）

1. `reproduction/assumptions.py` —— 假设登记册（`R66→R100` 条目；**任何配置改动前必读必登记**）
2. `docs/design/legacy_5g/dual_track_statement.md` —— §2 两轨配置表（当前值）、§5 残留清单（含"登记不追赶"项）、§7 数据溯源
3. `docs/reports/legacy_5g/handoff_20260821.md` + 顶部增补 —— 会话交接快照
4. `reproduction/core/cmappo_v3.py` / `reproduction/core/simulation_v4.py` / `reproduction/entrypoints/generate_paper_figures_v2.py` 中的 docstring（与登记册同步维护）

## 三、外部记忆文件状态

- `C:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop-test-Uplink-5G-TSN\project_memory.md`
  （IDE 工具记忆，止于 2026-08-01，指向**旧项目路径**）：已在其顶部加 SUPERSEDED 横幅，
  指向本仓库登记册。其中 "300 episodes 离线预训练" 与 "DDQN ε 1.0→0.1/200ep 退火" 两条
  硬约束仍被代码遵守且与论文不冲突，保留有效；其余配置类记述以上表为准。
- `C:\Users\Administrator\.trae-cn\memory\projects\-c-Users-Administrator-Desktop------Uplink-5G-TSN--p2-39b5da6dfe22f9a56beb\project_memory.md`
  （**当前项目路径**的 IDE 工具记忆，快照曾止于 2026-08-22，即 R76/R78 之前）：2026-08-26
  刷新至 R78 状态——修正过时项 "eta=2"（R71 起 η=4 为 Table III 公开值）、"AoS 尾部 aos=12"
  （R70 最终为两带标定：A=1.8% aos=15−hop / B=2.6% aos=17−hop）、"BeL 过冲源于碰撞密度"
  （R72/P94 改判论文内部张力，fc=2.5GHz 后 BeL=13.09% 过冲已不存在）；补充 fc=2.5GHz（R76）、
  RL 超参采纳（R71）、P99 裁决与 r76b 权重状态（R78）。该文件自动注入每个新会话，
  过时事实的误导杠杆最高（本次为主动排查发现，非误判后补救）。

## 四、维护规则

- 每次推翻旧结论时，必须在本表追加一行（与 `assumptions.py` 登记同步）。
- 归档移动只允许指向 `archive/`，且必须同步更新 `docs/design/legacy_5g/dual_track_statement.md` §7 与
  `archive/README.md` 中的路径引用。
- `artifacts/legacy_5g/logs/p70-p99` 与 `tools/p70-p99` 的文件名/路径**永不移动**（§7 溯源按路径引用）。
- 物理/配置级变更轮次（如 R71 超参、R76 载频）采纳提交后，**当日同步刷新**当前路径外部
  IDE 记忆文件（`.trae-cn\memory\projects\-c-Users-Administrator-Desktop------Uplink-5G-TSN--p2-*\project_memory.md`）；
  该文件自动注入每个新会话，是全系统误导杠杆最高的记忆载体（2026-08-26 曾发现其停留在
  R76 之前状态达 4 天/两轮物理变更）。
| 11 | （论文侧悬空项）Section VI-B 承诺的第四部分 coverage 实验在正文从未出现 | R74 全文扫描（L2066-2076 vs 结果节实际内容） | 论文自身遗漏（疑为修稿删减）；复现无缺失，勿再搜寻该实验 |
| 12 | "Δ=+3dB 会打破 heavy（MCG 冲到 18.56），存在与工作点独立的第二结构维度"（P97B，2026-08-23） | `archive/legacy_5g/tools/p98_heavy_interference_dimension.py`（同种子 totals 逐位一致，仅峰值统计口径不同）+ `p97d` 10-run 确认 | **已撤回**——单 run 平滑取最大值的统计伪影（heavy 逐子帧方差 10-70%）；官方峰窗口径下 heavy 三项与论文吻合，P97d 五判据全过后由 R76 采纳 |
| 13 | "light 侧绝对量级缺口 35-40%"（R75/P96，2026-08-22 登记为开放残留 §5-10） | `archive/legacy_5g/tools/p97d_operating_point_10run_confirm.py` + R76 重跑核验 | **已解决**——载频假设 2.5GHz (NR n41) 采纳后 light 绝对峰 13.1/14.7（原 9.6/10.6），heavy 12.9/27.2 双端闭合；§5-10 已改记 resolved |
| 14 | "d^-4 + 总噪声(-132dBm) 是最佳匹配"（Round 45 扫描，reproduction/core/system_model_v3.py 注释，2026-07-29） | R75/P96 绝对量级维度（该扫描只对齐比率） | 结论在其口径内仍成立，但**只覆盖比率维度**；绝对量级由 R76 的载频标定补全（该注释保留为历史，R76 注释已置于其上方） |
| 15 | "heavy 绝对值吻合（复现 heavy 物理被绝对级验证）"（R75 初版表述） | `p97_sinr_decomposition.py`（heavy 失败 68.5% 噪声性） | 修正为"fc=3.5GHz 时右错了理由（噪声极限非干扰极限）"；R76 后该疑虑消除（新工作点下 heavy 损失转向干扰主导模式） |
| 16 | "decode_strongest+9dB 对 PoL 近惰性、可考虑删除；`all` 过滤器承载 PoL 补偿（有 P99 背书）"（2026-08-26 消融前预测） | `archive/legacy_5g/tools/p100_calibration_knob_ablation.py`（4 臂阶梯，官方窗口口径，配对设计；`artifacts/legacy_5g/logs/p100_calibration_knob_ablation.json`） | **两条机制归因均被推翻**——K1 移除使 PoL +2.96pp（Poisson light 碰撞密度真实）；K2 `all` 在字面物理下是放大器非补偿器，PoL 对齐来自 K1+K3 阻尼。三旋钮为耦合系统：部分移除（B/C 臂）比两个端点都差，无安全渐进收窄路径。R100 登记，现状保留 |
