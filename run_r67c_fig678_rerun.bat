@echo off
cd /d C:\Users\Administrator\Desktop\test\Uplink_5G_TSN
echo R67C fig6_7+fig8 production rerun start > logs\r67c_fig678_rerun.log
echo START %DATE% %TIME% >> logs\r67c_fig678_rerun.log
E:\miniconda\python.exe -u generate_paper_figures_v2.py --figures 6-8 --skip-training --config-track calibration --num-subframes 1000 --eval-runs 10 --seed 42 >> logs\r67c_fig678_rerun.log 2>&1
echo EXITCODE=%ERRORLEVEL% >> logs\r67c_fig678_rerun.log
echo END %DATE% %TIME% >> logs\r67c_fig678_rerun.log
exit /b 0
