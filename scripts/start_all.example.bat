@echo off
set ROOT=%USERPROFILE%\Desktop\backend
set DATABASE_URL=mysql+pymysql://root:@127.0.0.1:3306/nids
set DASH_USER=prof
set DASH_PASSWORD=CHANGE-ME
start "Model backend" cmd /k "cd /d %ROOT% && call venv\Scripts\activate && cd backend && python -m uvicorn main:app --port 8001"
start "Dashboard" cmd /k "cd /d %ROOT% && call venv\Scripts\activate && cd backend\dashboard && python -m uvicorn gateway:app --port 8002"