# 既有5G-TSN扩展研究

`periodic_mechanism.py` 保存后续增加的周期服务、ABP/DBP及f-EDF等机制。`tools/` 保存当前实验链、验证与分析所需57个工具脚本；157个历史工具位于 `../../archive/legacy_5g/tools/`。

```powershell
python run.py extensions --list
python run.py extensions --steps r170 --fast
python -m extensions.legacy_5g.tools.r224_regime_sweep_probe --help
python -m extensions.legacy_5g.tools.verify_manuscript_numbers
```

`tool_registry.json` 记录每个工具的现位置，`paths.py` 供显式加载历史依赖。当前工具与历史工具在目录上分开；部分有效实验仍引用历史取证工具，这些依赖被保留。扩展继续复用复现核心，原复现入口不依赖周期扩展模块。

数据、检查点及研究图表统一位于 `../../artifacts/legacy_5g/`。`--fast` 会备份并恢复原证据文件。缺少模型时，部分入口仅校验历史日志，verify-only 不代表重新执行了学习策略实验。

现有虚拟CQF/影子服务机制和固定反馈试验属于先导工作；后续仍需对报文服务期限和可靠性调节反馈独立验证。
