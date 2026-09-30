# 无线TSN调度研究

仓库分为原论文复现、既有扩展、研究资料及独立Rel-20迁移准备四部分。整理前基线提交为 `195868f32a257aa4b94c29dd7924e263ce7604ea`，已推送远程 main。

| 目录 | 用途 |
|---|---|
| `reproduction/` | 5G-TSN原论文既有复现核心、参数和实验入口 |
| `extensions/legacy_5g/` | 后增机制、当前实验链与分析工具 |
| `artifacts/legacy_5g/` | 保留的模型、结果、日志及研究图表 |
| `docs/proposal/current/` | 当前开题报告及文献综述，内容与格式保留 |
| `docs/reports/` | 机制对照及项目整理记录 |
| `docs/literature/` | 原论文、文献与本地标准证据 |
| `docs/design/legacy_5g/` | 既有模型设计、实验口径与研究记录 |
| `docs/templates/`、`docs/reference_examples/` | 学校模板与成熟参考材料 |
| `archive/`、`docs/archive/` | 历史代码、构建源文件及旧阶段材料 |
| `r20_6g_tsn/` | 下一阶段独立迁移目录；迁移报告、方案及参数表集中在其`docs/`中 |
| `tests/` | 原有模型、调度及假设回归检查 |

## 常用命令

```powershell
python run.py reproduction --help
python run.py extensions --list
python run.py tests
python run.py migration
```

从其他目录调用时，使用 `python <仓库绝对路径>/run.py ...`；入口会统一工作目录。依赖见 `requirements.txt`，复现与新增实验详情分别见对应目录的 README。

## 研究边界

原论文模型与既有扩展保留在5G背景下，用于复现和比较。Rel-20工作以6G Radio研究资料为依据，先厘清时间尺度、无线资源与约束，再调整模型。迁移准备不包含完成的6G仿真器或已验证的新算法。

结构整理清单与验证记录见 `docs/reports/REPOSITORY_CLEANUP_20260930.md`。

五份主要迁移材料见[r20_6g_tsn目录说明](r20_6g_tsn/README.md)。
