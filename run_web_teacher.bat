@echo off
rem ---------------------------------------------------------------
rem  SilentInput : web test with the FROZEN 284M teacher (recommended)
rem  double-click this file; browser opens automatically
rem ---------------------------------------------------------------
chcp 936 >nul
setlocal
set "REPO=C:\git\SilentInput"
set "PY=%REPO%\.venv-win\Scripts\python.exe"
set "PORT=17890"
set "DATA=%REPO%\..\silentinput-data"

if not exist "%PY%" (
  echo [ERROR] python env not found: %PY%
  echo See "2. 环境安装" in C:\git\silentinput-data\INSTALL_AND_USAGE.md
  pause
  exit /b 1
)

echo ==========================================================
echo  SilentInput - teacher mode (CNVSR-284M + adapt, old daily acc 64.32%%)
echo  URL: http://127.0.0.1:%PORT%/
echo  用法：开启摄像头 - 录 15 秒以内无声中文 - 看候选与字错率
echo  关闭本窗口或按 Ctrl+C 即可停止服务
echo ==========================================================

start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:%PORT%/"
cd /d "%REPO%"
"%PY%" "%REPO%\test\web_server.py" --port %PORT% --adapt %DATA%\adapt\teacher-blend35.safetensors
echo.
echo [server stopped]
pause
