$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "Launching Backend (port 8000) and Frontend (port 3000) in separate PowerShell windows..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-File", "$Root\scripts\start_backend.ps1"
Start-Process powershell -ArgumentList "-NoExit", "-File", "$Root\scripts\start_frontend.ps1"
Write-Host "Backend API: http://127.0.0.1:8000/docs | Frontend UI: http://localhost:3000" -ForegroundColor Green
