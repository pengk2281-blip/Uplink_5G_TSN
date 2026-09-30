@echo off
cd /d "%~dp0..\..\.."
python -m extensions.legacy_5g.tools.r224_regime_sweep_probe --sweep %*
