<#
.SYNOPSIS
    Start AI Resume Intelligence Agent backend on Windows (local or LAN mode).
.EXAMPLE
    .\scripts\start_local.ps1
    .\scripts\start_local.ps1 -Lan -Port 8000 -CpuOnly
#>
param(
    [switch]$Lan,
    [switch]$CpuOnly,
    [int]$Port = 8000,
    [int]$Workers = 1
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error ".venv not found. Run .\scripts\setup_windows.ps1 first."
    exit 1
}

if ($CpuOnly) {
    $env:FORCE_CPU = "true"
}
$BindHost = if ($Lan -or $env:LAN_MODE -eq "true") { "0.0.0.0" } else { "127.0.0.1" }
if ($Lan) {
    $env:LAN_MODE = "true"
}

Write-Host "[STEP] Ensuring database schema is up to date..." -ForegroundColor Cyan
& $VenvPython -m alembic upgrade head

Write-Host "[START] Listening on http://${BindHost}:${Port} (Workers=$Workers)" -ForegroundColor Green
if ($BindHost -eq "0.0.0.0") {
    Write-Host "[INFO] LAN mode enabled. Ensure firewall allows TCP port $Port and AUTH_SECRET_KEY is non-default." -ForegroundColor Yellow
}

& $VenvPython -m uvicorn backend.main:app --host $BindHost --port $Port --workers $Workers

