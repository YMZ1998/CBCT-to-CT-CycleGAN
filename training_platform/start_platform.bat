@echo off
setlocal
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_platform.ps1" %*
if errorlevel 1 (
  echo.
  echo Failed to start training platform.
  echo If port 8501 is already occupied, try:
  echo   training_platform\start_platform.bat -Port 8502
  echo Or force restart 8501:
  echo   training_platform\start_platform.bat -KillPort
  echo.
  pause
)
