@echo off
rem ---------------------------------------------------------------
rem  SilentInput : command-line test on ONE video file (teacher mode)
rem  It prints CER for visual / qwen3 / prior decoding
rem ---------------------------------------------------------------
chcp 936 >nul
setlocal
set "REPO=C:\git\SilentInput"
set "PY=%REPO%\.venv-win\Scripts\python.exe"

if not exist "%PY%" (
  echo [ERROR] python env not found: %PY%
  pause
  exit /b 1
)

set "VIDEO=%~1"
if "%VIDEO%"=="" (
  set /p "VIDEO=请输入视频文件路径(可直接拖入本窗口后回车): "
)
if not exist "%VIDEO%" (
  echo [ERROR] file not found: %VIDEO%
  pause
  exit /b 1
)

set /p "REF=请输入参考汉字(用于算字错率，直接回车跳过): "

cd /d "%REPO%"
if "%REF%"=="" (
  "%PY%" "%REPO%\test\silent_input.py" --video "%VIDEO%" --text "测试"
) else (
  "%PY%" "%REPO%\test\silent_input.py" --video "%VIDEO%" --text "%REF%"
)
echo.
pause
