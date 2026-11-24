# 五车、九工位、三条上料线基准的恢复版本

2026-11-23 保存了“有余量时等一批余额反馈，再按实际进度配宽”的完整对照。作业覆盖约 19 小时，每 5 ms 定一次授权。无线轨迹 1811、1812 共用一份生产记录。前一版按生产统计时窗排表，是这次比较的参照。[业务结果](../../../r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md) · [事前协议](../../../r20_6g_tsn/artifacts/vibration_pending_feedback_v1/PROTOCOL.md)

## 从空目录恢复

把本目录的 [source.bundle](source.bundle)、[records.zip](records.zip)、[version.json](version.json) 和 [restore.py](restore.py) 放在一起即可恢复。前两个文件分别保存本地 Git 版本和数据。复制到另一块磁盘时请带齐这四个文件。Git 版本号为 `9f25497056449a0259a5f8d7cce639e252b00df0`。

在项目的本目录打开终端，使用 Windows、Git 和 Python 3.11 或以上版本。下面的命令会在项目的 `tmp` 下新建目录。包已复制到别处时，可指定其他可写的新目录。

```powershell
python restore.py ..\..\..\tmp\multiworkcell-restored --verify-results
```

带 `--verify-results` 时需要 NumPy 和 Windows 的 64 位 .NET Framework C# 编译器。脚本在新目录克隆代码、按原路径还原数据、逐文件核对 SHA-256，然后编译执行器、从冻结输入重建混合业务，并按保存的逐消息到达记录和授权记录重算结果。该模式只允许启动编译器。只需还原并核对文件时，可省略 `--verify-results`。

## 能恢复什么

| 内容 | 恢复目录中的位置与作用 |
| --- | --- |
| 源码和协议 | `tools/replay_vibration_pending_feedback.py` 和 `tools/audit_vibration_pending_feedback.py` 是执行与核对入口。快照保留它们实际使用的 Python 和 C# 源码，以及基准和前序协议。 |
| 业务与无线输入 | `r20_6g_tsn/artifacts/vehicle_workcell_infeed_overlap_v1/inputs/` 保存提取后的连续作业、流表、原始来源标识和指纹。两份定案时使用的无线输入在 `tmp/vehicle_workcell_service_history_v1/`。恢复时按其原始字节读取；来源、换算和适用边界见[无线输入说明](../../../r20_6g_tsn/artifacts/vehicle_workcell_service_history_v1/RADIO.md)。 |
| 参照与结果 | `r20_6g_tsn/artifacts/vibration_stat_window_v1/` 保存原规则，两条轨迹各一组。`r20_6g_tsn/artifacts/vibration_pending_feedback_v1/` 保存每条轨迹的连续规则与四个干预分支，包括逐消息收讫、逐笔授权及汇总。 |
| 版本与记录 | 恢复目录根部的 `BASELINE_FILES.json` 按原路径记录 224 个项目文件的长度、SHA-256 和保存位置。快照根部文档保留整理前的原文。在恢复目录中查本基准，请打开 `r20_6g_tsn/artifacts/vibration_pending_feedback_v1/REPORT.md`。 |

## 已验证的范围

在单独的新目录中，用 Python 3.12.14、NumPy 2.3.5 完成了恢复。六次编译通过，两条轨迹共十二组归档通过各自的原始指纹检查。每组核对 3,786,395 份消息，重算后 224 个文件仍与快照逐字节一致。可机读的版本和验证结果见[恢复凭证](version.json)。

这份快照以提取后的作业记录和固定无线输入为起点，覆盖上述基准的完整恢复与重新结算。其他历史实验继续从[交付索引](../../../CURRENT_DELIVERY.md)进入。整理前的[完整状态页](ACTIVE_RESEARCH_STATE.history.md)保留各轮解释和原证据链接。
