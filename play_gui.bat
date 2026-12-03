@echo off
cd /d "%~dp0"
set "ENGINE=SakuraReversi.exe"
if exist "uploads\SakuraReversi-66000-analyze.exe" set "ENGINE=uploads\SakuraReversi-66000-analyze.exe"
if exist "uploads\SakuraReversi-185700-analyze.exe" set "ENGINE=uploads\SakuraReversi-185700-analyze.exe"
if exist "uploads\SakuraReversi-198900-analyze.exe" set "ENGINE=uploads\SakuraReversi-198900-analyze.exe"
python reversi_gui.py --engine "%ENGINE%" --time-ms 800 --analysis-ms 400
if errorlevel 1 pause

