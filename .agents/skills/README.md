# Matt Pocock 项目级科研 Skill

本目录只安装了本项目当前需要的 Matt Pocock Skill，不安装整套插件。

## 来源与版本

- 仓库：https://github.com/mattpocock/skills
- 源提交：`5863806dd4e15c63174bee4e7515a4256792ecfa`
- 许可：MIT，见 `LICENSE-mattpocock-skills.txt`
- 安装日期：2026-11-17
- 安装范围：本项目 `.agents/skills`，不安装到全局目录

## 已安装 Skill

- `wayfinder`：用户显式调用；把一个大型研究方向拆成决策票，逐个解决。
- `research`：一手来源取证；本项目改为串行、只读、引用本地文件。
- `diagnosing-bugs`：工程故障诊断；只在存在具体工程故障时使用。
- `code-review`：变更审查；本项目改为串行，并增加“科研有效性”第三轴。
- `grilling`：通过多轮提问收敛决策；事实由 Agent 查，决定由用户做。
- `domain-modeling`：术语和领域模型辨析；未经批准不创建词汇表或 ADR。
- `to-spec`：把已讨论内容整理为实验协议草案；不发布到 issue tracker。

未安装 `implement-spec`、`tdd`、`to-tickets` 等偏软件交付或并发实现的 Skill。

## 本地覆盖规则

每个 `SKILL.md` 的 frontmatter 后面都增加了 “Project execution constraints (local override)” 一节。它覆盖与项目冲突的原始指令：

- 串行执行，不启动后台 Agent、并行子 Agent 或并发研究任务；
- 默认只读，不修改代码、配置、目标文件、协议或冻结证据；
- 不自动创建报告、issue tracker、分支或 pull request；
- 不启动训练、回放、仿真或外部任务；
- 人工决策必须由用户明确作出，不能由 Agent 代替；
- 协议冻结不等于运行授权。

原始 Skill 正文保留，便于审计和后续升级。升级时重新取上游版本并重新应用这些覆盖规则，不要直接覆盖本地约束。

## 在 Codex 中使用

在 Codex App 的会话输入框中按 `$`，选择对应 Skill，例如：

```text
$wayfinder 为本轮九网关中间容量诊断建立决策票，只读取证，不运行实验。
```

调用策略：

- `wayfinder`、`to-spec`、`diagnosing-bugs`、`code-review`、`grilling`、`domain-modeling` 只允许用户显式选择，避免在别的任务里自动触发。
- `research` 可由模型按任务匹配，也可显式选择；它仍受只读、串行、未批准不写文件的覆盖规则约束。

## 已验证

通过 Codex App Server 的 `skills/list` 查询本项目工作目录，七个 Skill 均为 `scope=repo`、`enabled=true`，无加载错误。Codex 的模型可见提示中只保留 `research` 作为可自动匹配 Skill，其余六个不会自动进入别的任务上下文。

## 适用范围

这些 Skill 只改变科研决策、取证、诊断和审查的组织方式，不替代：

- `THESIS_GOALS.md` 的目标与决策边界；
- 各实验的 `PROTOCOL` 和冻结 `REPORT`；
- 项目的 Git 隔离和“不并发跑实验”规则；
- 用户对训练、代码修改和对外结论的最终决定权。
