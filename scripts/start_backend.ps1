$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "Applying Alembic database migrations..." -ForegroundColor Cyan
& "$Root\.venv\Scripts\alembic.exe" upgrade head

Write-Host "Starting MSEDCL Asset Intelligence FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
& "$Root\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
