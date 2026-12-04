<#
.SYNOPSIS
    Windows setup script for AI Resume Intelligence Agent.
.DESCRIPTION
    Checks Python 3.11+, Node.js/npm, Docker, Ollama, Tesseract; creates .venv;
    installs backend and frontend dependencies; initializes .env (only if absent)
    with a random AUTH_SECRET_KEY; runs Alembic migrations; and verifies the install.
.EXAMPLE
    .\scripts\setup_windows.ps1
    .\scripts\setup_windows.ps1 -CpuOnly -LanMode -NetworkResumeDirs "\\fileserver\HR\Resumes,D:\Archive\CVs"
#>
param(
    [switch]$CpuOnly,
    [switch]$LanMode,
    [string]$NetworkResumeDirs = "",
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== AI Resume Intelligence Agent - Windows Setup ===" -ForegroundColor Cyan

# 1. Detect Python >= 3.11
$PythonCmd = $null
foreach ($candidate in @("py -3.12", "py -3.11", "python")) {
    try {
        $parts = $candidate -split " "
        $exe = $parts[0]
        $args = if ($parts.Length -gt 1) { $parts[1..($parts.Length-1)] } else { @() }
        $verOut = & $exe @args -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $verOut) {
            $ver = [version]$verOut.Trim()
            if ($ver -ge [version]"3.11") {
                $PythonCmd = $candidate
                Write-Host "[OK] Detected Python $verOut via '$candidate'" -ForegroundColor Green
                break
            }
        }
    } catch {}
}
if (-not $PythonCmd) {
    Write-Error "Python 3.11 or newer is required. Install from https://www.python.org/downloads/windows/ and re-run."
    exit 1
}

# 2. Check optional system tools
foreach ($tool in @("node", "npm", "docker", "ollama", "tesseract", "psql")) {
    if (Get-Command $tool -ErrorAction SilentlyContinue) {
        Write-Host "[OK] Optional tool found: $tool" -ForegroundColor Green
    } else {
        Write-Host "[INFO] Optional tool not found on PATH: $tool" -ForegroundColor Yellow
    }
}

# 3. Create virtual environment
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[STEP] Creating Python virtual environment in .venv..." -ForegroundColor Cyan
    $parts = $PythonCmd -split " "
    if ($parts.Length -gt 1) {
        & $parts[0] $parts[1] -m venv .venv
    } else {
        & $parts[0] -m venv .venv
    }
}

Write-Host "[STEP] Installing Python dependencies..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r requirements.txt

# 4. Initialize .env safely (NEVER overwrite existing .env)
$EnvFile = Join-Path $RepoRoot ".env"
$EnvExample = Join-Path $RepoRoot ".env.example"
if (-not (Test-Path $EnvFile)) {
    if (Test-Path $EnvExample) {
        Copy-Item $EnvExample $EnvFile
    } else {
        New-Item -ItemType File -Path $EnvFile -Force | Out-Null
    }
    $GeneratedSecret = & $VenvPython -c "import secrets; print(secrets.token_urlsafe(48))"
    $content = Get-Content $EnvFile -Raw
    if ($content -match "AUTH_SECRET_KEY=.*") {
        $content = $content -replace "AUTH_SECRET_KEY=.*", "AUTH_SECRET_KEY=$GeneratedSecret"
    } else {
        $content += "`nAUTH_SECRET_KEY=$GeneratedSecret`n"
    }
    if ($CpuOnly) {
        $content = $content -replace "FORCE_CPU=.*", "FORCE_CPU=true"
    }
    if ($LanMode) {
        $content = $content -replace "LAN_MODE=.*", "LAN_MODE=true"
    }
    if ($NetworkResumeDirs) {
        $content = $content -replace "NETWORK_RESUME_DIRS=.*", "NETWORK_RESUME_DIRS=$NetworkResumeDirs"
    }
    Set-Content -Path $EnvFile -Value $content -Encoding UTF8
    Write-Host "[OK] Created .env with generated AUTH_SECRET_KEY." -ForegroundColor Green
} else {
    Write-Host "[OK] Existing .env preserved (not modified)." -ForegroundColor Green
}

# 5. Run database migrations
Write-Host "[STEP] Running Alembic database migrations..." -ForegroundColor Cyan
& $VenvPython -m alembic upgrade head

# 6. Build React frontend if npm is available
if (-not $SkipFrontend -and (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "[STEP] Installing and building React frontend..." -ForegroundColor Cyan
    Push-Location (Join-Path $RepoRoot "frontend")
    npm install
    npm run build
    Pop-Location
}

# 7. Run installation verification
Write-Host "[STEP] Verifying installation and hardware fallback..." -ForegroundColor Cyan
& $VenvPython scripts/verify_install.py

Write-Host "`nSetup complete. Start the server with: .\scripts\start_local.ps1" -ForegroundColor Green

