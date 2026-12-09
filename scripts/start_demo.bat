@echo off
set REPO=%~dp0..
if "%DATABASE_URL%"=="" set DATABASE_URL=mysql+pymysql://root:@127.0.0.1:3306/nids
if "%DASH_USER%"=="" set DASH_USER=prof
if "%DASH_PASSWORD%"=="" set DASH_PASSWORD=CHANGE-ME
for /f "delims=" %%i in ('"%REPO%\venv\Scripts\python.exe" "%REPO%\scripts\active_bundle.py"') do set MODEL_DIR=%%i
echo Model bundle: %MODEL_DIR%
start "Model backend" cmd /k "cd /d %REPO%\backend && call %REPO%\venv\Scripts\activate && python -m uvicorn main:app --port 8001"
start "Dashboard" cmd /k "cd /d %REPO%\dashboard && call %REPO%\venv\Scripts\activate && python -m uvicorn gateway:app --port 8002"