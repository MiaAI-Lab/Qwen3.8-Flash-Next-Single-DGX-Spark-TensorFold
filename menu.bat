@echo off
rem Double-click entry for the interactive menu (menu.ps1). Kept ASCII-only.
rem Prefers pwsh (PowerShell 7+): menu.ps1 is UTF-8 (no BOM) with Chinese strings,
rem which Windows PowerShell 5.1 misreads without a BOM. Falls back to powershell
rem only when pwsh is absent (zh strings may render as mojibake there).
cd /d "%~dp0"
where pwsh >nul 2>nul
if %errorlevel%==0 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0menu.ps1"
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0menu.ps1"
)
if errorlevel 1 pause