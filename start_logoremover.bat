@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Die Umgebung ist noch nicht eingerichtet.
  echo Bitte zuerst ausfuehren: powershell -ExecutionPolicy Bypass -File setup_env.ps1
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m src.app
