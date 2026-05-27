@echo off
cd /d "%~dp0"
start "FlaskServer" python app.py
timeout /t 3 /nobreak >nul
start http://127.0.0.1:5000
pause
taskkill /fi "windowtitle eq FlaskServer" /f >nul 2>&1
