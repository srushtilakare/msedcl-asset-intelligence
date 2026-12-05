$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$FrontendModules = Join-Path $Root "frontend\node_modules"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment (.venv) not found. Run '.\scripts\setup_windows.ps1' first."
}
if (-not (Test-Path $FrontendModules)) {
    throw "frontend\node_modules is missing. Run '.\scripts\setup_windows.ps1' first."
}

Write-Host "Launching Backend and Frontend in separate PowerShell windows..." -ForegroundColor Cyan
Start-Process powershell -WorkingDirectory $Root -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $Root "scripts\start_backend.ps1")
Start-Process powershell -WorkingDirectory (Join-Path $Root "frontend") -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $Root "scripts\start_frontend.ps1")
Write-Host "Backend API: http://127.0.0.1:8000/docs | Frontend UI: http://localhost:3000" -ForegroundColor Green
