@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "VQA_EXPERIMENT_DIR="
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)
if not exist "backbones\b32.safetensors" goto missing
if not exist "backbones\l336.safetensors" goto missing
if not exist "full_runs_l336\E_L336\best.pt" goto missing_vqa
"%PY%" -B -u demo_app.py --open
if errorlevel 1 pause
exit /b
:missing
echo CLIP weights missing. Run python download_backbones.py and python download_weights.py as described in README.md.
pause
exit /b 1
:missing_vqa
echo VQA weights missing. Run python download_weights.py as described in README.md.
pause
exit /b 1
