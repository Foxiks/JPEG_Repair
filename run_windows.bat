@echo off
cd /d "%~dp0"
python jpeg_repair.py %*
if errorlevel 1 pause
