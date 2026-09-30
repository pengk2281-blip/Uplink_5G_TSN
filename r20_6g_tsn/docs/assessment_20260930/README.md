# 2026-09-30迁移评估证据

本目录保存读取和核查结果；不是新无线模型的实现。

## 阅读入口

- [完整评估报告](../R16到Rel20_迁移可行性评估与执行方案_20260930.md)
- [参数缺口清单](../R20建模参数缺口清单_20260930.md)
- [分阶段执行计划](../R16到Rel20_分阶段执行计划_20260930.md)
- [35项逐项映射](../R16到Rel20_逐项迁移映射表_20260930.md)

## 证据文件

- `local_inventory.json`：用户本地9份DOCX的路径、哈希和提取策略。
- `paper_inventory.json`：用户本地4篇论文原PDF的读取记录。
- `local_sources/`、`paper_sources/`：正文提取，含表格；PDF公式以原件为准。
- `official_ran12_retrieval.json`：官方归档下载的SHA及成员。本地RAN1 clean、RAN2正文与同版归档逐行去空白后相同。
- `latest_ran3_retrieval.json`、`38760-3-070.zip`、`local_sources/R3-263610.txt`：官方V0.7.0全文。
- `ran3_060_to_070.diff`：本地旧版与新版文本差异，用于追踪；不是协议变化已全部适配的声明。
- `archive_versions.json`：官方目录查询；38.960下载返回403。未取得全文，不据其填写参数。
- `online_retrieval.json`：首次受限环境访问失败记录；之后官方zip下载成功分别记在上述归档记录中。
- `code_audit.json`：10份代码的定义位置、时基参数读取位置与哈希；包括先导及辅助脚本。
- `runtime_probe.json`：SystemParameters实际值和热噪声/样本量核算。
- `readiness_check.json`：准备有效，但仍有17项未定义，尚不可训练。
- 两张UTF-8 BOM CSV与对应JSON：35项映射、36项参数。

本轮没有修改运行模型/配置，也没有以阶段准备检查代替无线模型验证。
