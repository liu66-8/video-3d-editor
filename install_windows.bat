@echo off
chcp 65001 >nul
title Install Dependencies
echo Installing dependencies, please keep network connected...
D:\Anaconda\envs\cv-project\python.exe -m pip install --upgrade pip
D:\Anaconda\envs\cv-project\python.exe -m pip install -r requirements.txt
echo Installation completed.
pause