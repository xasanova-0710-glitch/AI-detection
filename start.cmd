@echo off
setlocal
cd /d "%~dp0"
set "MAIL_PY=.venv\Scripts\python.exe"
if exist "..\.venv\Scripts\dw-mail.exe" set "MAIL_PY=..\.venv\Scripts\python.exe"
if exist "%MAIL_PY%" goto check
where py >nul 2>nul
if errorlevel 1 (
    python -m venv .venv
) else (
    py -3 -m venv .venv
)
if errorlevel 1 goto failed
:check
"%MAIL_PY%" -c "import fastapi,uvicorn,sklearn,zxingcpp,razdel,multipart,jinja2,PIL" >nul 2>nul
if errorlevel 1 (
    "%MAIL_PY%" -m pip install .
    if errorlevel 1 goto failed
)
echo http://127.0.0.1:8766/demo
"%MAIL_PY%" -m uvicorn app:app --host 127.0.0.1 --port 8766
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python 3.12 and the installation instructions in README.md.
pause
exit /b 1
