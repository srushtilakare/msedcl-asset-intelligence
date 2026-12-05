param(
    [switch]$InstallML,
    [switch]$SkipFrontend,
    [switch]$ConfirmDbUpgrade
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

Push-Location $Root
try {
    Write-Host "MSEDCL Asset Intelligence — Windows Setup" -ForegroundColor Green
    Write-Host "Project Root: $Root"

    # 1. Check required software
    Write-Step "Checking required software (Python, Node.js, FFmpeg/FFprobe)"
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        throw "Python 3.12+ is required but 'python' was not found on PATH."
    }
    $pyVersionText = & python --version 2>&1
    Write-Host "Found: $pyVersionText"
    if ($pyVersionText -match "Python\s+(\d+)\.(\d+)") {
        $maj = [int]$Matches[1]
        $min = [int]$Matches[2]
        if ($maj -lt 3 -or ($maj -eq 3 -and $min -lt 12)) {
            Write-Warning "Python 3.12+ is recommended (detected $pyVersionText)."
        }
    }

    $nodeCmd = Get-Command node -ErrorAction SilentlyContinue
    $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if (-not $SkipFrontend) {
        if (-not $nodeCmd -or -not $npmCmd) {
            throw "Node.js (v20+ LTS) and npm.cmd are required for the frontend. Install Node.js or pass -SkipFrontend."
        }
        Write-Host "Found Node.js $(& node -v) / npm $(& npm.cmd -v)"
    }

    $ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
    $ffprobeCmd = Get-Command ffprobe -ErrorAction SilentlyContinue
    if (-not $ffmpegCmd -or -not $ffprobeCmd) {
        Write-Warning "FFmpeg and/or FFprobe not found on PATH. Video preparation and annotated video generation require FFmpeg/FFprobe."
    } else {
        Write-Host "Found FFmpeg ($($ffmpegCmd.Source)) and FFprobe ($($ffprobeCmd.Source))"
    }

    # 2. Create local virtual environment if missing
    Write-Step "Checking Python virtual environment (.venv)"
    $VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
    $VenvAlembic = Join-Path $Root ".venv\Scripts\alembic.exe"
    if (-not (Test-Path $VenvPython)) {
        Write-Host "Creating virtual environment at .venv ..."
        & python -m venv (Join-Path $Root ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create virtual environment."
        }
    } else {
        Write-Host "Existing virtual environment found at .venv (preserving)."
    }

    # 3. Install core backend dependencies
    Write-Step "Installing core backend dependencies (requirements.txt)"
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install backend dependencies from requirements.txt."
    }

    # 4. Optional ML dependency installation
    if ($InstallML) {
        Write-Step "Installing optional ML dependencies (requirements-ml.txt)"
        & $VenvPython -m pip install -r (Join-Path $Root "requirements-ml.txt")
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install ML dependencies from requirements-ml.txt."
        }
    } else {
        Write-Host "`n[Info] Skipping heavy ML packages (pass -InstallML to install torch/ultralytics/onnxruntime)." -ForegroundColor Yellow
    }

    # 5. Environment configuration (never overwrite existing .env)
    Write-Step "Checking environment configuration (.env)"
    $EnvPath = Join-Path $Root ".env"
    $EnvExample = Join-Path $Root ".env.example"
    if (-not (Test-Path $EnvPath)) {
        if (Test-Path $EnvExample) {
            Copy-Item -Path $EnvExample -Destination $EnvPath
            Write-Host "Created .env from .env.example."
        } else {
            Write-Warning ".env.example not found; skipped creating .env."
        }
    } else {
        Write-Host "Existing .env found; preserving without modification."
    }

    # 6. Create required application directories
    Write-Step "Ensuring required application directories exist"
    $RequiredDirs = @(
        "data\raw",
        "data\processed",
        "data\outputs",
        "models\detection",
        "models\classification\pole_type",
        "models\attributes\pole_material",
        "logs"
    )
    foreach ($rel in $RequiredDirs) {
        $full = Join-Path $Root $rel
        if (-not (Test-Path $full)) {
            New-Item -ItemType Directory -Path $full -Force | Out-Null
            Write-Host "Created directory: $rel"
        }
    }

    # 7. Safe SQLite database initialization / migration
    Write-Step "Checking SQLite database initialization and Alembic migrations"
    $DbPath = Join-Path $Root "data\msedcl.db"
    if (-not (Test-Path $DbPath)) {
        Write-Host "No existing database at data\msedcl.db. Running fresh Alembic upgrade head..."
        & $VenvAlembic upgrade head
        if ($LASTEXITCODE -ne 0) {
            throw "Alembic initial migration failed."
        }
    } else {
        Write-Host "Existing SQLite database detected at data\msedcl.db." -ForegroundColor Yellow
        $doUpgrade = $ConfirmDbUpgrade.IsPresent
        if (-not $doUpgrade) {
            $reply = Read-Host "Backup and run 'alembic upgrade head' on existing database? Type YES to confirm (anything else skips)"
            $doUpgrade = ($reply -eq "YES")
        }
        if ($doUpgrade) {
            $ts = Get-Date -Format "yyyyMMdd_HHmmss"
            $backupPath = "$DbPath.bak_$ts"
            Copy-Item -Path $DbPath -Destination $backupPath
            Write-Host "Database backed up to: $backupPath" -ForegroundColor Green
            & $VenvAlembic upgrade head
            if ($LASTEXITCODE -ne 0) {
                throw "Alembic migration failed. Backup is preserved at $backupPath"
            }
        } else {
            Write-Host "Skipped migrating existing database. Create a backup and run '.\.venv\Scripts\alembic.exe upgrade head' manually when ready." -ForegroundColor Yellow
        }
    }

    # 8. Install frontend dependencies from lockfile
    if (-not $SkipFrontend) {
        Write-Step "Installing frontend dependencies from package-lock.json (npm.cmd ci)"
        $FrontendDir = Join-Path $Root "frontend"
        $LockFile = Join-Path $FrontendDir "package-lock.json"
        if (-not (Test-Path $LockFile)) {
            throw "frontend\package-lock.json not found; cannot perform reproducible install."
        }
        Push-Location $FrontendDir
        try {
            & npm.cmd ci
            if ($LASTEXITCODE -ne 0) {
                throw "npm.cmd ci failed in frontend\."
            }
        } finally {
            Pop-Location
        }
    }

    # 9. Run lightweight environment verification
    Write-Step "Running lightweight environment preflight check"
    & $VenvPython (Join-Path $Root "scripts\check_environment.py")
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Environment preflight reported missing required items; review the output above."
    }

    Write-Host "`nSetup completed successfully." -ForegroundColor Green
} finally {
    Pop-Location
}
