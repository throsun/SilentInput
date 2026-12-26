@echo off
rem ---------------------------------------------------------------
rem  SilentInput : web test with the three distilled students
rem  student = baseline, student_viseme = viseme-adapted,
rem  student_nasal = front/back-nasal-adapted
rem ---------------------------------------------------------------
chcp 936 >nul
setlocal
set "REPO=C:\git\SilentInput"
set "PY=%REPO%\.venv-win\Scripts\python.exe"
set "DATA=C:\git\silentinput-data"
set "PORT=17891"

if not exist "%PY%" (
  echo [ERROR] python env not found: %PY%
  pause
  exit /b 1
)
if not exist "%DATA%\student\student-v2b.pt" (
  echo [ERROR] student checkpoints missing under %DATA%\student
  pause
  exit /b 1
)

echo ==========================================================
echo  SilentInput - student mode (baseline / viseme / nasal)
echo  URL: http://127.0.0.1:%PORT%/
echo  页面下拉框可切换：学生基线 / 视位适配 / 前后鼻音适配
echo  注意：学生模型跨说话人准确率仍低（1%%-4%%），仅作对比测试
echo  关闭本窗口或按 Ctrl+C 即可停止服务
echo ==========================================================

start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:%PORT%/"
cd /d "%REPO%"
"%PY%" "%REPO%\test\web_server.py" --port %PORT% --students student=%DATA%\student\student-v2b.pt student_viseme=%DATA%\student\student-v3b.pt student_nasal=%DATA%\student\student-v4b.pt
echo.
echo [server stopped]
pause
