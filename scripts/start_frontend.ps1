param(
    [int]$Port = 3000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $Root "frontend"

function Test-PortListening([int]$TargetPort) {
    try {
        $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
        return ($listeners | Where-Object { $_.Port -eq $TargetPort } | Measure-Object).Count -gt 0
    } catch {
        return $false
    }
}

$npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npmCmd) {
    throw "npm.cmd not found on PATH. Install Node.js v20+ LTS before starting the frontend."
}

$nodeModules = Join-Path $FrontendDir "node_modules"
if (-not (Test-Path $nodeModules)) {
    throw "frontend\node_modules is missing. Run '.\scripts\setup_windows.ps1' (or 'cd frontend; npm.cmd ci') first."
}

if (Test-PortListening $Port) {
    Write-Warning "Port $Port is already in use. Frontend may already be running at http://localhost:$Port."
    exit 0
}

Push-Location $FrontendDir
try {
    Write-Host "Starting MSEDCL Asset Intelligence Next.js frontend on http://localhost:$Port ..." -ForegroundColor Green
    & npm.cmd run dev -- --port $Port
} finally {
    Pop-Location
}
