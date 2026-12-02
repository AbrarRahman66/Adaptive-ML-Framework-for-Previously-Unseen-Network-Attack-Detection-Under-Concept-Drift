@echo off
title Cloudflare tunnel
where cloudflared >nul 2>nul
if errorlevel 1 (
  echo cloudflared was not found. Close this window, open a NEW terminal, and try again.
  echo If it still fails, run:  winget install --id Cloudflare.cloudflared
  pause
  exit /b
)
echo.
echo Public link: look for the line ending in .trycloudflare.com below.
echo Press Ctrl+C or close this window to turn the public link OFF.
echo.
cloudflared tunnel --url http://localhost:8002
pause