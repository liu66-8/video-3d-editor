@echo off
chcp 65001 >nul
title 三维可视化与智能编辑系统

:: ================================================================
::  三维可视化与智能编辑系统 — Windows 启动脚本
::
::  支持两种运行模式:
::    1. 开发模式 — 使用本机 Python + Streamlit 直接运行 app.py
::    2. 打包模式 — 双击 exe 旁边的 启动.bat 运行已打包版本
:: ================================================================

cd /d "%~dp0"

echo.
echo ================================================
echo   三维可视化与智能编辑系统
echo ================================================
echo.

:: ---- 模式判断：是否有打包的 exe ----
if exist "Video3DEditor.exe" (
    echo [模式] 打包版本
    echo.
    echo 正在启动系统...
    start "" "Video3DEditor.exe"
    echo.
    echo 浏览器将自动打开，如未打开请访问:
    echo   http://localhost:8501
    echo.
    echo 按任意键退出本窗口（不影响系统运行）
    pause >nul
    exit /b 0
)

:: ---- 开发模式：查找 Python ----
echo [模式] 开发模式 - 需要 Python 环境

:: 尝试常见 Python 路径
set PYTHON=
for %%p in (
    python
    python3
    py
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "D:\Anaconda\python.exe"
    "C:\Python310\python.exe"
    "C:\Python311\python.exe"
    "C:\Python312\python.exe"
    "C:\Python313\python.exe"
) do (
    if not defined PYTHON (
        %%p --version >nul 2>&1
        if not errorlevel 1 set PYTHON=%%p
    )
)

if not defined PYTHON (
    echo [错误] 未找到 Python!
    echo.
    echo 请确保 Python 已安装并添加到系统 PATH,
    echo 或编辑本脚本手动指定 Python 路径。
    echo.
    pause
    exit /b 1
)

echo Python: %PYTHON%
%PYTHON% --version

:: ---- 检查依赖 ----
echo.
echo 检查依赖...
%PYTHON% -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [警告] 未安装 Streamlit，正在尝试安装依赖...
    %PYTHON% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请手动运行:
        echo   %PYTHON% -m pip install -r requirements.txt
        pause
        exit /b 1
    )
)

:: ---- 查找可用端口 ----
echo.
echo 正在启动系统...

:: ---- 启动 Streamlit ----
start "" %PYTHON% -m streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true --browser.serverAddress=localhost --browser.gatherUsageStats=false

:: ---- 等待服务启动后打开浏览器 ----
echo 等待服务启动...
timeout /t 3 /nobreak >nul
start http://localhost:8501

echo.
echo ================================================
echo 系统已启动!
echo 浏览器访问: http://localhost:8501
echo 按 Ctrl+C 停止服务
echo ================================================
echo.

pause
