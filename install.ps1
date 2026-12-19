# Helix Agent installer for Windows (PowerShell)
#
#   irm https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.ps1 | iex
#
# Installs Helix into %USERPROFILE%\.helix\app, creates helix.cmd and helix.ps1
# launchers in %USERPROFILE%\.helix\bin, adds that folder to your PATH and
# launches `helix setup` when run interactively.
#
# Environment overrides:
#   HELIX_INSTALL_ROOT  installation root (default: $HOME\.helix)
#   HELIX_REPO_URL      repository URL (default: https://github.com/sumaldevservices-alt/Helix)
#   HELIX_BRANCH        branch or tag (default: main)
#   HELIX_PYTHON        path to a Python 3.10+ interpreter
#   HELIX_NO_SETUP=1    skip launching the setup wizard at the end

$ErrorActionPreference = "Stop"

$Repo = if ($env:HELIX_REPO_URL) { $env:HELIX_REPO_URL.TrimEnd("/") } else { "https://github.com/sumaldevservices-alt/Helix" }
if ($Repo.EndsWith(".git")) { $Repo = $Repo.Substring(0, $Repo.Length - 4) }
$Branch = if ($env:HELIX_BRANCH) { $env:HELIX_BRANCH } else { "main" }
$Root = if ($env:HELIX_INSTALL_ROOT) { $env:HELIX_INSTALL_ROOT } else { Join-Path $HOME ".helix" }
$AppDir = Join-Path $Root "app"
$BinDir = Join-Path $Root "bin"
$RunSetup = ($env:HELIX_NO_SETUP -ne "1")

function Say([string]$Text) { Write-Host "  $Text" }
function Step([string]$Text) { Write-Host ""; Write-Host "  $Text" -ForegroundColor Yellow }
function Ok([string]$Text) { Write-Host "  OK  $Text" -ForegroundColor Green }
function Fail([string]$Text) { Write-Host "  X   $Text" -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "  HELIX AGENT · installer" -ForegroundColor Yellow
Write-Host ""

# ── 1. Python 3.10+ ──────────────────────────────────────────────────────────
Step "Python"
$PythonExe = $null
$PythonArgs = @()
$candidates = @()
if ($env:HELIX_PYTHON) { $candidates += ,@($env:HELIX_PYTHON) }
if (Get-Command py -ErrorAction SilentlyContinue) { $candidates += ,@("py", "-3") }
if (Get-Command python -ErrorAction SilentlyContinue) { $candidates += ,@("python") }
if (Get-Command python3 -ErrorAction SilentlyContinue) { $candidates += ,@("python3") }

foreach ($candidate in $candidates) {
    $exe = $candidate[0]
    $prefix = @($candidate | Select-Object -Skip 1)
    try {
        $version = & $exe @prefix -c "import sys; print('.'.join(map(str, sys.version_info[:2])))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $version) {
            $parts = $version.Trim().Split(".")
            if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10)) {
                $PythonExe = (Get-Command $exe -ErrorAction SilentlyContinue).Source
                if (-not $PythonExe) { $PythonExe = $exe }
                $PythonArgs = $prefix
                Ok "Using Python $version ($PythonExe)"
                break
            }
        }
    } catch { }
}
if (-not $PythonExe) {
    Fail "Python 3.10+ was not found. Install it from https://www.python.org/downloads/ and run this installer again."
}

# ── 2. Download ──────────────────────────────────────────────────────────────
Step "Download"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$ZipUrl = "$Repo/archive/refs/heads/$Branch.zip"
$TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("helix-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
$ZipPath = Join-Path $TempRoot "helix.zip"
$ExtractPath = Join-Path $TempRoot "extract"

Say "Downloading $ZipUrl"
try {
    Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipPath -UseBasicParsing
} catch {
    Fail "Could not download Helix from GitHub: $($_.Exception.Message)"
}
Expand-Archive -Path $ZipPath -DestinationPath $ExtractPath -Force
$Inner = Get-ChildItem -Path $ExtractPath -Directory | Select-Object -First 1
if (-not $Inner) { Fail "Downloaded archive was empty." }

if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
Move-Item -Path $Inner.FullName -Destination $AppDir
Remove-Item -Recurse -Force $TempRoot -ErrorAction SilentlyContinue
Ok "Helix source ready in $AppDir"

# ── 3. Launchers ─────────────────────────────────────────────────────────────
Step "Launcher"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$PyArgLine = (@($PythonArgs) -join " ")
$CmdLauncher = @"
@echo off
set "PYTHONPATH=$AppDir;%PYTHONPATH%"
"$PythonExe" $PyArgLine -m helix %*
"@
Set-Content -Path (Join-Path $BinDir "helix.cmd") -Value $CmdLauncher -Encoding ASCII

$PsLauncher = @"
`$env:PYTHONPATH = "$AppDir;`$env:PYTHONPATH"
& "$PythonExe" $PyArgLine -m helix @args
"@
Set-Content -Path (Join-Path $BinDir "helix.ps1") -Value $PsLauncher -Encoding UTF8

$env:PYTHONPATH = "$AppDir;$env:PYTHONPATH"
$Version = & $PythonExe @PythonArgs -m helix --version 2>$null
if ($LASTEXITCODE -ne 0 -or -not $Version) { Fail "Helix could not start. Check the Python installation." }
Ok "Installed $Version"

# ── 4. PATH ──────────────────────────────────────────────────────────────────
Step "User PATH"
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) { $UserPath = "" }
$PathEntries = $UserPath.Split(";") | Where-Object { $_ -ne "" }
if ($PathEntries -contains $BinDir) {
    Say "Already present in your user PATH"
} else {
    $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Say "Added $BinDir to your user PATH"
}
$env:Path = "$BinDir;$env:Path"

# ── 5. Setup wizard ──────────────────────────────────────────────────────────
$ConfigFile = Join-Path $(if ($env:HELIX_HOME) { $env:HELIX_HOME } else { $Root }) "config.json"
if ($RunSetup) {
    Step "Setup"
    if (Test-Path $ConfigFile) {
        Ok "Existing configuration found at $ConfigFile (run ``helix setup`` to change it)"
    } else {
        try {
            & (Join-Path $BinDir "helix.cmd") setup
        } catch {
            Say "Setup was not completed; run ``helix setup`` when ready."
        }
    }
}

Write-Host ""
Write-Host "  Helix Agent installed" -ForegroundColor Yellow
Say "launcher: $BinDir\helix.cmd"
Say "source:   $AppDir"
Write-Host ""
Ok "Open a new terminal and start chatting with: helix"
Say "Update later with: helix update"
Write-Host ""
