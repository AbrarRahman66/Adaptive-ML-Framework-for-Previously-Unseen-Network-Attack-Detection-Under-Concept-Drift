@echo off
setlocal
REM Run from an Administrator terminal so Npcap can capture packets.
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "DATABASE_URL=mysql+pymysql://root:@127.0.0.1:3306/nids"
set "MODEL_API=http://127.0.0.1:8001"
set "NIDS_INTERFACE=Intel(R) Ethernet Controller (2) I225-V"
set "DASH_USER=prof"
REM Leave DASH_PASSWORD unset to generate a one-time password in the dashboard terminal.

start "NIDS model API" cmd /k "cd /d %ROOT%\backend && call .venv\Scripts\activate.bat && set DATABASE_URL=%DATABASE_URL% && python -m uvicorn main:app --host 127.0.0.1 --port 8001"
start "NIDS dashboard" cmd /k "cd /d %ROOT%\dashboard && call ..\backend\.venv\Scripts\activate.bat && set DATABASE_URL=%DATABASE_URL% && set MODEL_API=%MODEL_API% && set NIDS_INTERFACE=%NIDS_INTERFACE% && set DASH_USER=%DASH_USER% && python -m uvicorn gateway:app --host 127.0.0.1 --port 8002"
echo Use the dashboard Start/Stop live monitoring button. The CSV sender is for CSV replay; live capture posts flows directly to the model API.
endlocal
