@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv-audio\Scripts\python.exe" (
    echo 请先按 README.md 的首次准备步骤安装音频环境。
    pause
    exit /b 1
)
".venv-audio\Scripts\python.exe" -X utf8 -m jianpu.web --open --quit-on-enter %*
if errorlevel 1 pause
