@echo off
chcp 65001 >nul
title 打包 - 三维可视化与智能编辑系统

echo.
echo ================================================
echo   三维可视化与智能编辑系统 — 一键打包
echo ================================================
echo.

:: ---- 查找 Python ----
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
) do (
    if not defined PYTHON (
        %%p --version >nul 2>&1
        if not errorlevel 1 set PYTHON=%%p
    )
)

if not defined PYTHON (
    echo [错误] 未找到 Python!
    echo 请安装 Python 3.10+ 并添加到 PATH。
    pause
    exit /b 1
)

echo [信息] Python: %PYTHON%
echo.

:: ---- 运行打包脚本 ----
%PYTHON% build_exe.py %*

if errorlevel 1 (
    echo.
    echo [失败] 打包过程出错，请检查上方日志。
) else (
    echo.
    echo [成功] 打包完成!
    echo 输出目录: dist\Video3DEditor\
    echo 可执行文件: dist\Video3DEditor\Video3DEditor.exe
)

echo.
pause
