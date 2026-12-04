$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location "$Root\frontend"

Write-Host "Starting MSEDCL Asset Intelligence Next.js frontend on http://localhost:3000 ..." -ForegroundColor Green
& npm.cmd run dev
