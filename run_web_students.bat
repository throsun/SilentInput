@echo off
rem ---------------------------------------------------------------
rem  SilentInput : web test with the three distilled students
rem  student_v7 = char expanded-trained v7b (2635 clauses),
rem  student_syllable = VALLR-style syllable + pinyin->hanzi LM (v6b),
rem  student_nasal = front/back-nasal-adapted (v4b)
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
if not exist "%DATA%\student\student-v7b-best.pt" (
  echo [ERROR] student checkpoints missing under %DATA%\student
  pause
  exit /b 1
)

echo ==========================================================
echo  SilentInput - student mode (v5b char / v6b syllable / v4b nasal)
echo  URL: http://127.0.0.1:%PORT%/
echo  页面下拉框可切换：字级扩充版 v7b / 音节版 v6b(拼音->汉字LM) / 鼻音版 v4b
echo  注意：学生模型跨说话人字准仍低（约2%%-4%%），线上请以教师模式为主
echo  关闭本窗口或按 Ctrl+C 即可停止服务
echo ==========================================================

start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:%PORT%/"
cd /d "%REPO%"
"%PY%" "%REPO%\test\web_server.py" --port %PORT% --students student_v7=%DATA%\student\student-v7b-best.pt student_syllable=%DATA%\student\student-v6b-best.pt student_nasal=%DATA%\student\student-v4b-best.pt
echo.
echo [server stopped]
pause
