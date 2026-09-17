@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ================================================================
echo  R224  sigma 全量扫描：跨工况增益曲线 + 归一化捕获率
echo  规模：5 个 sigma 点 x 5 个种子 = 30 次训练，串行约 9 小时
echo  可断点续跑：中断后重新双击本文件即可，已完成的 run 会自动跳过
echo  逐条结果：logs\r224_runs\*.json      汇总：logs\r224_regime_sweep_probe.json
echo ================================================================
"C:\Users\KPP\miniconda3\envs\myenv\python.exe" tools\r224_regime_sweep_probe.py --sweep
echo.
echo [R224] 结束。按任意键关闭。
pause >nul
