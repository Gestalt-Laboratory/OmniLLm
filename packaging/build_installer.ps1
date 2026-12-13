param(
    [switch]$SkipFrontend,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if (-not $SkipFrontend) {
    Write-Host "[1/3] Building MicroHarness & OmniLLm React frontends..." -ForegroundColor Cyan
    Push-Location (Join-Path $Root "external\MicroHarness\frontend")
    cmd /c "npm run build"
    if ($LASTEXITCODE -ne 0) { throw "MicroHarness frontend build failed" }
    Pop-Location
    Push-Location (Join-Path $Root "frontend")
    cmd /c "npm run build"
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
    Pop-Location
}

Write-Host "[2/3] Bundling OmniLLm.exe with PyInstaller..." -ForegroundColor Cyan
Push-Location $Root
& (Join-Path $Root ".venv\Scripts\python.exe") -m PyInstaller --noconfirm --clean (Join-Path $Root "packaging\OmniLLm.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
Pop-Location

if (-not $SkipInstaller) {
    Write-Host "[3/3] Compiling Inno Setup installer..." -ForegroundColor Cyan
    $isccCandidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    $iscc = $isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) {
        $cmd = Get-Command iscc -ErrorAction SilentlyContinue
        if ($cmd) { $iscc = $cmd.Source }
    }
    if (-not $iscc) {
        throw "ISCC.exe (Inno Setup 6) not found. Install via: winget install --id JRSoftware.InnoSetup --scope user"
    }
    & $iscc (Join-Path $Root "packaging\OmniLLm.iss")
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compile failed" }
    Write-Host "Installer created in $(Join-Path $Root 'release')" -ForegroundColor Green
}
