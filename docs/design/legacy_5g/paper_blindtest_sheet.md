# §15.1 三句话叙事盲测材料（T-1 周执行单）

> 用途：给 3 位未参与本项目的同行读摘要，要求用三句话复述"问题、发现、意义"。
> 通过判据（标准 §15.1）：3 人中 ≥2 人复述出 2/3/3 分结构（2=问题、3=发现、
> 3=意义均落在对应槽位）；否则按缺口重写 Abstract/Intro。
> 材料版本：2026-09-09（正文 v4.0 空白叙事；被读文本 = `docs/design/legacy_5g/paper_manuscript_draft.md`
> 的 Abstract 段，与 `docs/design/legacy_5g/paper_blindtest_reader_packet.md` 同步，禁止提供本页
> 模板给读者）。

## 发给读者的指令（照抄）

Read the attached abstract once, then write three sentences in your own words:
(1) what problem the paper addresses; (2) what it found; (3) why it matters.
Do not copy sentences verbatim.

## 复述评分模板（组织者使用）

| 槽位 | 满分复述要素（任一命中即给分） |
| --- | --- |
| 1 问题 | GF-NOMA 上行调度研究按（近）纯事件流建模，真实小区中占主体的周期控制流被塌缩为负载标量，子帧级到达相位未建模未受控 → 该未建模维度是高周期占比下 e2e 交付的绑定失败（相位对齐坍缩） |
| 2 发现 | 坍缩是域受限现象（β 悬崖、P 单调、onset 随人口左移，最深 -68.1%/-77.3%）；修复杠杆 = 子帧级到达均衡而非类语义/随机化/专用授权——确定性零信令 ABP/DBP 机制族达随机扩散上界并严格优于 SRp；桥侧第二失败族 = 注入顺序 freshness 死亡，f-EDF 可证明最优修复，两层可加组合 +87.6%/+75.9% |
| 3 意义 | 相位配置是部署期与"负载"同级的调度自由度；认知 = 可观测配置驱动规则选择（监控而非策略网络，学习层增量 ≤+4.3% 有界）；机制类声称的评测需守恒生成器 + 相位对照协议 |

## 记录表

| 读者 | 1 问题 (2分) | 2 发现 (3分) | 3 意义 (3分) | 总分 /8 | 备注 |
| --- | --- | --- | --- | --- | --- |
| A |  |  |  |  |  |
| B |  |  |  |  |  |
| C |  |  |  |  |  |

通过判据：≥2 人 2/3/3 槽位全命中。未通过 → 按 §15.1 缺口重写 Abstract/Intro
并重测一轮，记录在 `docs/design/legacy_5g/paper_blindtest_sheet.md` 的"历轮记录"节。

## 历轮记录

| 轮次 | 日期 | 读者数 | 命中人数 (2/3/3) | 通过? | 缺口摘要 / 重写动作 |
| --- | --- | --- | --- | --- | --- |
| 1 |  |  |  |  |  |

> 执行说明：发给读者的文本 = `docs/design/legacy_5g/paper_blindtest_reader_packet.md`（仅摘要 +
> 三句话指令，不含模板/评分表）；组织者用上方评分模板逐槽位打分后回填本表。
