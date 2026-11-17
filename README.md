# 无线TSN调度研究

当前题目为《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。当前工作是K-J1显式时序与共同因果模型上的有限学习诊断；原论文复现和较早迁移阶段保留为独立历史。

## 从这里开始

1. [THESIS_GOALS.md](THESIS_GOALS.md)：唯一目标正文与决策边界，不替代实验协议。
2. [ACTIVE_RESEARCH_STATE.md](ACTIVE_RESEARCH_STATE.md)：当前任务、准确入口、实时凭证和下一步边界。
3. [无线核心地图](r20_6g_tsn/README.md)：场景、环境、菜单、学习器、VQ和测试的职责。
4. [CURRENT_DELIVERY.md](CURRENT_DELIVERY.md)：主要交付及历史入口。
5. [项目文献集](docs/literature/README.md)：相关论文、标准资料、阅读建议及全文入口。

`goals.md`仅是历史指针，旧正文哈希约束仍按所属冻结协议解释。

## 目录职责

| 目录 | 用途 |
|---|---|
| `r20_6g_tsn/research/` | 当前无线模块及冻结历史实验包；当前必读范围见核心地图 |
| `r20_6g_tsn/artifacts/` | 协议、执行脚本、冻结凭证与结果；含仍被依赖的文件，不能当缓存批量删除 |
| `r20_6g_tsn/configs/`、`model/`、`tests/` | 配置、公共组件与针对性验证；准确版本以冻结清单为准 |
| `r20_6g_tsn/docs/` | 当前协议说明和历史材料，不能仅凭文件名中的“当前”判断版本 |
| `reproduction/` | 原5G-TSN论文复现 |
| `extensions/legacy_5g/`、`artifacts/legacy_5g/` | 既有5G扩展及证据 |
| `rl_training/`、`baseline_training/` | 较早阶段实现，不是当前学习入口 |
| `docs/` | 开题材料、文献、报告与模板 |
| `archive/` | 历史材料、整理凭证与恢复说明 |
| `r20_6g_tsn/research_runtime/`、`tmp/` | 外部工具与来源材料；部分被历史代码引用，不能整体删除 |

## 命令的实际含义

| 命令 | 作用 |
|---|---|
| `python run.py --help` | 查看旧统一入口，不启动实验 |
| `python run.py reproduction --help` | 原论文复现入口 |
| `python run.py train ...` | 原论文复现训练，**不是当前K-J1训练** |
| `python run.py tests` | 根目录旧模型测试，**不是当前无线全套验证** |
| `python run.py migration` | 较早迁移记录检查，**不是当前训练准入结论** |

当前执行脚本及协议见状态页。阅读入口不构成重启已停止实验、追加训练或使用确认集的授权。

## 保存与整理

2026-11-03整理保持算法、数据隔离、判据和冻结输入原字节；历史状态移到明确的历史阅读页，实验目录保持原路径。恢复包、Git快照及归档边界见[整理记录](archive/reorganization/20261103_project_cleanup/README.md)。

所有结果须按所属模型和协议解释；现有研究不是完整3GPP一致性认证或真实工业部署验证。
