@echo off
cd /d C:\Users\Administrator\Desktop\test\Uplink_5G_TSN
E:\miniconda\python.exe tools\r67c2_pipeline_variant.py --trials 2 --subframes 1000 > logs\r67c2_run.log 2>&1
echo EXITCODE=%ERRORLEVEL% >> logs\r67c2_run.log
