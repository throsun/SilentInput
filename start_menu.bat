@echo off
rem ---------------------------------------------------------------
rem  SilentInput launcher menu (double-click this file)
rem   1 = web test with teacher (recommended)
rem   2 = web test with 3 students (baseline/viseme/nasal)
rem   3 = command-line test on one video
rem   4 = open accuracy tracker (xlsx)
rem   5 = quit
rem ---------------------------------------------------------------
chcp 936 >nul
setlocal
set "REPO=C:\git\SilentInput"
set "DATA=C:\git\silentinput-data"

:menu
cls
echo ==========================================================
echo   SilentInput 中文唇语 - 启动菜单
echo ==========================================================
echo   1) 网页测试 - 冻结教师模式（推荐，日常口播字准 60.97%%）
echo   2) 网页测试 - 学生模型（v7b字级扩充 / v6b音节 / v4b鼻音）
echo   3) 命令行测试 - 指定一个视频文件
echo   4) 打开准确率追踪表 results_tracker.xlsx
echo   5) 退出
echo ==========================================================
set "CHOICE="
set /p "CHOICE=请选择 (1-5): "
if "%CHOICE%"=="1" (
  call "%REPO%\run_web_teacher.bat"
  goto menu
)
if "%CHOICE%"=="2" (
  call "%REPO%\run_web_students.bat"
  goto menu
)
if "%CHOICE%"=="3" (
  call "%REPO%\run_cli_eval.bat"
  goto menu
)
if "%CHOICE%"=="4" (
  start "" "%DATA%\results_tracker.xlsx"
  goto menu
)
if "%CHOICE%"=="5" (
  echo bye
  exit /b 0
)
echo [无效选项]
timeout /t 2 /nobreak >nul
goto menu
