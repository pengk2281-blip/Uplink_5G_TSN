# 原论文复现

此目录保留《A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in Industrial Internet of Things Systems》的既有复现模型、算法及实验入口。论文全文提取见 `../docs/literature/original_paper.md`，参数表见 `configs/`。

## 入口

在仓库根目录使用已安装 numpy、matplotlib、torch 的 Python 环境：

```powershell
python run.py reproduction --help
python run.py reproduction --mode simulate --smoke --figures 5,6,7,9,10 --fig67-track static --skip-training --config-track fidelity --fig910-assumption-profile fig910_public --results-dir reproduction/outputs/smoke --output-dir reproduction/outputs/figures
python run.py train --help
python run.py verify --help
python run.py tests
```

完整图5—12实验入口为 `entrypoints/run_all.bat` 或 `entrypoints/run_all.sh`，支持 calibration 与 fidelity 两种既有口径。正式结果位于 `../artifacts/legacy_5g/`，新试运行结果建议写入 `outputs/`。完整实验可能需要重新训练缺失检查点，小规模静态仿真通过不代表全部论文结果已复现。

## 边界

`core/` 是本次整理前已使用的复现版本，不是未经修改的作者原始代码。它包含历史忠实度修正及部分可选扩展开关；本次只调整导入和路径，保留算法与默认参数。已有修正及口径见 `assumptions.py` 和 `../docs/design/legacy_5g/`。后续新增机制位于 `../extensions/legacy_5g/`，Rel-20研究在独立目录开展。

原模型的 MCG-GF-NOMA、CTU、SIC、固定 SINR 门限、保护带及 ACK 时序属于原论文模型，保留用于复现；它们是否能用于6G模型需逐项核查。
