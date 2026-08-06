@echo off
REM ============================================================================
REM  Uplink_5G_TSN - SCG V1 decode-parity diagnosis (Track 3 Stage 2)
REM  SCG gets MCG-parity K-repetition decoding (K=4-slot_index), latency model
REM  unchanged. Diagnostic only; no production code touched.
REM  Log: logs\scg_v1_decode_parity.log   Out: logs\scg_v1_decode_parity.json
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

echo Using interpreter: %PYTHON%
%PYTHON% -u tools\scg_v1_decode_parity.py --subframes 1000 --seed 42 > logs\scg_v1_decode_parity.log 2>&1
set RC=%ERRORLEVEL%

echo Exit code: %RC% >> logs\scg_v1_decode_parity.log
exit /b %RC%
