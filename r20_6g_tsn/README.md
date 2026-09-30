# Rel-20 / Towards 6G-TSN迁移工作目录

本目录用于独立开展迁移评估、模型设计及后续验证。原论文复现保留在`../reproduction/`，既有5G扩展保留在`../extensions/legacy_5g/`。

## 迁移材料

五份主要材料统一保存在`docs/`：

1. [迁移可行性评估与执行方案](docs/R16到Rel20_迁移可行性评估与执行方案_20260930.md)
2. [R20建模参数缺口清单](docs/R20建模参数缺口清单_20260930.md)
3. [分阶段执行计划](docs/R16到Rel20_分阶段执行计划_20260930.md)
4. [逐项迁移映射表](docs/R16到Rel20_逐项迁移映射表_20260930.md)
5. [原迁移深度分析报告](docs/R16到R20_6G-TSN迁移深度分析报告.md)

深度分析报告保留为既有研究记录；复核结论、修正及实施门槛以本次评估与执行方案为准。

## 配套资料

- [本轮核查证据与CSV/JSON表格](docs/assessment_20260930/README.md)
- [迁移依据登记](docs/SOURCE_REGISTER.md)
- [既有迁移准备清单](MIGRATION_R16_TO_R20.md)

## 当前执行状态

已完成G1模型/事件边界审查，G2参数闭合进行中。新无线模拟器与RL尚未建立，未知参数保留待确认。

- [当前唯一执行主线](docs/DOCS_EXECUTION_INDEX.md)
- [阶段结果与剩余缺口](docs/MIGRATION_PROGRESS.md)
- [阶段2参数配置](configs/study_profile.json)
- [稳定来源与版本](configs/source_registry.json)

```powershell
python run.py migration
python run.py migration --strict-ready
python -m unittest discover -s r20_6g_tsn/tests -v
```

命令在项目根目录执行；`run.py`也支持从其他目录通过绝对路径调用。正常检查返回0表示已知记录有效，不表示可训练；严格检查在参数及模型/基线门槛未完成时返回2。
