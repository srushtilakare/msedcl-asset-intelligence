param(
    [string]$ApiHost = "",
    [int]$Port = 0,
    [switch]$AutoMigrate
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Get-EnvSetting([string]$Key, [string]$DefaultValue) {
    $envFile = Join-Path $Root ".env"
    if (Test-Path $envFile) {
        foreach ($line in Get-Content $envFile) {
            $trimmed = $line.Trim()
            if ($trimmed -and -not $trimmed.StartsWith("#") -and $trimmed -match "^$Key=(.*)$") {
                return $Matches[1].Trim().Trim('"').Trim("'")
            }
        }
    }
    return $DefaultValue
}

function Test-PortListening([int]$TargetPort) {
    try {
        $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
        return ($listeners | Where-Object { $_.Port -eq $TargetPort } | Measure-Object).Count -gt 0
    } catch {
        return $false
    }
}

Push-Location $Root
try {
    $VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
    $VenvAlembic = Join-Path $Root ".venv\Scripts\alembic.exe"
    if (-not (Test-Path $VenvPython) -or -not (Test-Path $VenvAlembic)) {
        throw "Virtual environment (.venv) not found. Run '.\scripts\setup_windows.ps1' first."
    }

    $resolvedHost = if ($ApiHost) { $ApiHost } else { Get-EnvSetting "API_HOST" "127.0.0.1" }
    $resolvedPort = if ($Port -gt 0) { $Port } else { [int](Get-EnvSetting "API_PORT" "8000") }

    if (Test-PortListening $resolvedPort) {
        Write-Warning "Port $resolvedPort is already in use. Backend may already be running at http://${resolvedHost}:${resolvedPort}."
        exit 0
    }

    $DbRelOrAbs = Get-EnvSetting "DATABASE_PATH" "data/msedcl.db"
    $DbPath = if ([System.IO.Path]::IsPathRooted($DbRelOrAbs)) { $DbRelOrAbs } else { Join-Path $Root $DbRelOrAbs }

    if (-not (Test-Path $DbPath)) {
        Write-Host "Initializing fresh SQLite database via Alembic..." -ForegroundColor Cyan
        & $VenvAlembic upgrade head
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to initialize database with Alembic."
        }
    } elseif ($AutoMigrate) {
        $ts = Get-Date -Format "yyyyMMdd_HHmmss"
        Copy-Item -Path $DbPath -Destination "$DbPath.bak_$ts"
        Write-Host "Backed up database to $DbPath.bak_$ts and applying Alembic migrations..." -ForegroundColor Cyan
        & $VenvAlembic upgrade head
        if ($LASTEXITCODE -ne 0) {
            throw "Alembic migration failed."
        }
    }

    Write-Host "Starting MSEDCL Asset Intelligence FastAPI backend on http://${resolvedHost}:${resolvedPort} ..." -ForegroundColor Green
    & $VenvPython -m uvicorn backend.app.main:app --host $resolvedHost --port $resolvedPort
} finally {
    Pop-Location
}
