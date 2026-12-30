@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto python
py -3.12 uruchom_https.py %*
goto koniec
:python
python uruchom_https.py %*
:koniec
pause
