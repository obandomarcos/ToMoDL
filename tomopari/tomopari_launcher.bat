@echo off
rem ===========================================================================
rem  Tomopari launcher (Windows 10/11 x64): install and start napari with Tomopari
rem
rem  Works on a new machine: double-click it (no terminal knowledge needed). This
rem  .bat starts PowerShell, which runs the code below the marker line at the
rem  bottom of this file. It:
rem    1. uses the Tomopari source it is in, else downloads it,
rem    2. installs the Visual C++ runtime if it is missing (asks for admin),
rem    3. creates a Python 3.13 environment (.venv) with uv,
rem    4. installs PyTorch (CUDA or CPU, chosen from the NVIDIA driver), napari
rem       and Tomopari,
rem    5. downloads any missing model weights and launches napari with Tomopari.
rem  Later runs launch straight away.
rem
rem  No uv cache is left behind: uv works in <tomopari folder>\.uv-cache, which is
rem  deleted after the installation.
rem
rem  Outside a checkout, the source goes into %USERPROFILE%\tomopari. To start
rem  again from nothing, delete that folder.
rem
rem  Usage:  tomopari_launcher.bat [--reinstall] [napari arguments...]
rem            --reinstall  rebuild the environment (also after a source update)
rem  Env:    TOMOPARI_REPO, TOMOPARI_REF  GitHub repository and branch to
rem                                       download instead of the default
rem          TOMOPARI_PYTHON=3.13         Python version of the environment
rem          TOMOPARI_SETUP_ONLY=1        install, but do not start napari
rem
rem  A GPU needs the NVIDIA driver; this script does not install it.
rem ===========================================================================
setlocal
set "TOMOPARI_SCRIPT_DIR=%~dp0"
set "TOMOPARI_SCRIPT=%~f0"
set "TOMOPARI_ARGS=%*"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText($env:TOMOPARI_SCRIPT); $i=$t.IndexOf('#'+'#POWERSHELL#'+'#'); & ([scriptblock]::Create($t.Substring($i)))"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo Tomopari launcher failed. See the message above.
    pause
)
exit /b %RC%
##POWERSHELL##
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # much faster Invoke-WebRequest
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$NapariSpec    = 'napari[pyside6,optional]'
# 1.8.8 keeps its sampling grids between calls, which the speed relies on
$RadonSpec     = 'qbi-radon==1.8.8'
# the versions the reference outputs of the tests hold for
$TorchSpec     = 'torch==2.12.0'
$CvSpec        = 'opencv-python-headless==5.0.0.93'
$PythonVersion = if ($env:TOMOPARI_PYTHON) { $env:TOMOPARI_PYTHON } else { '3.13' }
$Repo          = if ($env:TOMOPARI_REPO) { $env:TOMOPARI_REPO } else { 'obandomarcos/ToMoDL' }
$Ref           = if ($env:TOMOPARI_REF) { $env:TOMOPARI_REF } else { 'main' }
$Weights       = 'tomodl100_state_dict.ckpt', 'tomodl500_sd.ckpt',
                 'tomodl128_Unet_sd.ckpt', 'tomodl256_Unet_sd.ckpt', 'tomodl512_Unet_sd.ckpt'
$ScriptDir     = "$env:TOMOPARI_SCRIPT_DIR".TrimEnd('\')

# Split our own flag from the arguments that go on to napari.
$Reinstall = $false
$NapariArgs = @()
foreach ($a in ("$env:TOMOPARI_ARGS" -split '\s+' | Where-Object { $_ })) {
    if ($a -in '--reinstall', '-reinstall') { $Reinstall = $true }
    else { $NapariArgs += $a }
}

function Test-TomopariDir([string]$Path) {
    $Path -and (Test-Path (Join-Path $Path 'setup.py')) -and
    (Test-Path (Join-Path $Path 'src\tomopari\napari.yaml'))
}

# Run a native command and fail the script if it exits non-zero.
function Invoke-Native {
    & $args[0] $args[1..($args.Count - 1)]
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $($args -join ' ')" }
}

# True when the command exits with 0; its output is discarded.
function Test-Native {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $args[0] $args[1..($args.Count - 1)] *> $null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
    finally { $ErrorActionPreference = $old }
}

# Delete the install cache; $CacheDir is set only while installing.
function Remove-InstallCache {
    if (-not $CacheDir -or -not (Test-Path $CacheDir)) { return }
    # rd copes with the long paths that Remove-Item of Windows PowerShell cannot
    cmd /c "rd /s /q `"$CacheDir`""
    if (Test-Path $CacheDir) { Write-Warning "Could not delete $CacheDir; it is safe to delete by hand." }
}

# PyTorch needs the Visual C++ runtime.
function Install-VcRuntime {
    $system = Join-Path $env:SystemRoot 'System32'
    if ((Test-Path (Join-Path $system 'msvcp140.dll')) -and (Test-Path (Join-Path $system 'vcruntime140_1.dll'))) {
        return
    }
    Write-Host 'Installing the Visual C++ runtime (Windows asks for permission)...'
    $file = Join-Path $env:TEMP 'vc_redist.x64.exe'
    Invoke-WebRequest -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $file -UseBasicParsing
    $process = Start-Process -FilePath $file -ArgumentList '/install', '/quiet', '/norestart' -Verb RunAs -Wait -PassThru
    Remove-Item $file -ErrorAction SilentlyContinue
    # 3010: done, restart needed later; 1638: a newer version is already there
    if ($process.ExitCode -notin 0, 3010, 1638) { throw "vc_redist failed (exit code $($process.ExitCode))." }
}

$CacheDir = $null
$TempDir = $null
try {
    # -----------------------------------------------------------------------
    # 1. Locate or download the Tomopari source
    # -----------------------------------------------------------------------
    $ProjectDir = $null
    foreach ($candidate in $ScriptDir, (Join-Path $ScriptDir 'tomopari'), (Get-Location).Path) {
        if (Test-TomopariDir $candidate) { $ProjectDir = $candidate; break }
    }
    if (-not $ProjectDir) { $ProjectDir = Join-Path $env:USERPROFILE 'tomopari' }

    if (-not (Test-Path $ProjectDir)) {
        $TempDir = Join-Path (Split-Path $ProjectDir) ".tomopari-download-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
        New-Item -ItemType Directory -Path $TempDir | Out-Null
        $zip = Join-Path $TempDir 'source.zip'
        Write-Host "Downloading Tomopari ($Repo, $Ref)..."
        Invoke-WebRequest -Uri "https://github.com/$Repo/archive/$Ref.zip" -OutFile $zip -UseBasicParsing
        Expand-Archive -Path $zip -DestinationPath $TempDir
        $extracted = Get-ChildItem $TempDir -Directory | ForEach-Object { Join-Path $_.FullName 'tomopari' } |
            Where-Object { Test-TomopariDir $_ } | Select-Object -First 1
        if (-not $extracted) { throw "$Repo ($Ref) has no tomopari folder." }
        Move-Item $extracted $ProjectDir
    }
    if (-not (Test-TomopariDir $ProjectDir)) { throw "$ProjectDir is not a Tomopari source folder." }

    Set-Location $ProjectDir
    $VenvDir   = Join-Path $ProjectDir '.venv'
    $PythonExe = Join-Path $VenvDir 'Scripts\python.exe'
    $Marker    = Join-Path $VenvDir '.tomopari_installed'

    # The weights come with the source. Fetch those that are missing or are only
    # a placeholder (a few bytes).
    function Get-Weights {
        $folder = Join-Path $ProjectDir 'src\tomopari\processors'
        foreach ($name in $Weights) {
            $path = Join-Path $folder $name
            if ((Test-Path $path) -and ((Get-Item $path).Length -gt 100000)) { continue }
            Write-Host "Downloading model weights $name ..."
            try {
                Invoke-WebRequest -Uri "https://raw.githubusercontent.com/$Repo/$Ref/tomopari/src/tomopari/processors/$name" `
                    -OutFile "$path.part" -UseBasicParsing
                if ((Get-Item "$path.part").Length -le 100000) { throw 'the file is too small' }
                Move-Item "$path.part" $path -Force
            } catch {
                Remove-Item "$path.part" -ErrorAction SilentlyContinue
                Write-Warning "Could not download $name; ToMoDL needs it. The next start tries again."
            }
        }
    }

    function Start-Tomopari {
        Get-Weights
        if ($env:TOMOPARI_SETUP_ONLY -eq '1') {
            Write-Host 'Setup finished (TOMOPARI_SETUP_ONLY=1).'
            exit 0
        }
        Write-Host 'Launching napari with Tomopari... (keep this window open)'
        & $PythonExe -m napari -w tomopari @NapariArgs
        exit $LASTEXITCODE
    }

    # Already installed? Launch straight away.
    if (-not $Reinstall -and (Test-Path $Marker) -and (Test-Path $PythonExe) -and
        (Test-Native $PythonExe -c 'import napari, torch, tomopari')) {
        Start-Tomopari
    }

    Install-VcRuntime
    Write-Host "Setting up Tomopari with Python $PythonVersion in $VenvDir ..."

    # -----------------------------------------------------------------------
    # 2. uv and the virtual environment
    # -----------------------------------------------------------------------
    # uv's default install directory, including on subsequent script runs.
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    # an old uv cannot choose the PyTorch build by itself
    if (-not (Get-Command uv -ErrorAction SilentlyContinue) -or
        -not ((& uv pip install --help) -match '--torch-backend')) {
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw 'uv was installed but is not on PATH; open a new terminal and run this script again.'
        }
    }

    if ($Reinstall -and (Test-Path $VenvDir)) { Remove-Item $VenvDir -Recurse -Force }
    Remove-Item $Marker -ErrorAction SilentlyContinue
    # A cache of our own, deleted afterwards. Same disk as the environment, so the
    # files are hard-linked, not copied, and stay when the cache is removed.
    $CacheDir = Join-Path $ProjectDir '.uv-cache'
    $env:UV_CACHE_DIR = $CacheDir
    $env:UV_LINK_MODE = 'hardlink'   # a symlink would break with the cache deleted
    Invoke-Native uv venv --python $PythonVersion --allow-existing $VenvDir

    # -----------------------------------------------------------------------
    # 3. PyTorch, napari and Tomopari (from source)
    # -----------------------------------------------------------------------
    Write-Host 'Installing PyTorch (a large download)...'
    try {
        Invoke-Native uv pip install --python $PythonExe $TorchSpec --torch-backend=auto
    } catch {
        Write-Warning "No $TorchSpec for this machine; installing the newest PyTorch that fits."
        Invoke-Native uv pip install --python $PythonExe torch --torch-backend=auto
    }

    Write-Host 'Installing napari and Tomopari...'
    Invoke-Native uv pip install --python $PythonExe $NapariSpec $RadonSpec $CvSpec 'dask[array]' -e $ProjectDir

    Invoke-Native $PythonExe -c "import torch, tomopari; print('[OK] PyTorch uses the GPU' if torch.cuda.is_available() else '[INFO] No usable NVIDIA GPU: Tomopari runs on the CPU.')"

    New-Item -ItemType File -Path $Marker -Force | Out-Null
    Remove-InstallCache
    Write-Host 'Installation complete.'
    Start-Tomopari
} catch {
    Write-Host ''
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Remove-InstallCache   # a failed or interrupted installation
    if ($TempDir -and (Test-Path $TempDir)) { Remove-Item $TempDir -Recurse -Force -ErrorAction SilentlyContinue }
}
