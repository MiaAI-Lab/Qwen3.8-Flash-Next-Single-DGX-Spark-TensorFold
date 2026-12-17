# One-command, from-scratch build of the Qwen3.8-Flash-Next NVFP4 recipe on Windows 11 ARM64.
#
# WHAT THIS SCRIPT PRODUCES
#   The repository provides scripts, patches and docs. This script recreates everything the
#   engine needs on this machine: the TensorFold checkout, the non-GPL runtime DLLs, the
#   locally built FFmpeg stack, and finally tensorfold\dist\native with the engine binary.
#
# WHAT IT DOES (stages run in dependency order; each stage is idempotent)
#   1. preflight  - detect Zig 0.17, VS2022 BuildTools ARM64, CUDA 13.4, git/python/curl/tar.
#                   -PreflightOnly / -NoAutoSetup: detect only; full build self-heals Zig + VSBT.
#   2. source     - fetch TensorFold v1.2.7 at the pinned commit into .\tensorfold (if absent).
#   3. patches    - apply patches\windows\*.patch (LF-normalized) via scripts\apply-patches.ps1.
#   4. runtime    - download the non-GPL runtime DLLs (turbojpeg / webp / pdfium / tfgrammar)
#                   from pinned upstream releases and extract them into third_party\optional-libs.
#   5. video      - assemble the FFmpeg video stack natively via scripts\build-gpl-video.ps1:
#                   pinned wheel DLLs + source tarball headers + zig dlltool import libs + tfvideo.dll.
#   6. engine     - zig build native install -> tensorfold\dist\native\bin\tensorfold-native.exe,
#                   then install all runtime DLLs into dist\native\lib (scripts\build.ps1).
#   7. verify     - check ARM64 PE headers, runtime DLL presence and capabilities --json.
#
# PREREQUISITES / SELF-SETUP (fully native Windows ARM64 - no MSYS2, no conda, no cross toolchain)
#   - Zig 0.17.0 (aarch64-windows) ............ auto-downloaded when missing; deploy path is
#                   user-customizable via -ZigDir / ZIG_DIR (env or .env_windows), see ZIG DEPLOY PATH
#   - Visual Studio 2022 Build Tools ARM64 .... auto-installed silently when elevated
#   - CUDA Toolkit 13.4 (nvcc.exe) ............ operator installs it (menu [7]->[4] silent install
#                                               or by hand); script only detects and prompts
#   - git, python, curl, tar on PATH .......... must be present
#   -PreflightOnly / -NoAutoSetup never download or install anything.
#
# USAGE
#   powershell -ExecutionPolicy Bypass -File .\build.ps1                      # all stages
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -PreflightOnly       # only detect tools
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -SkipVideo           # DIAGNOSTIC ONLY: engine + runtime, no video
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -Stage source        # a single stage
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -Stage runtime -ForceRuntime
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -ZigDir D:\tools\zig   # deploy/build with your own Zig dir
#   ZIG_DIR=D:\tools\zig in .env_windows (or the environment) persists the Zig deploy path for every build;
#   resolution: -ZigExe (full path) > -ZigDir > env ZIG_DIR > .env_windows ZIG_DIR > default.
#   NVCC=<full nvcc.exe path> resolves the same way (-Nvcc > env NVCC > .env_windows NVCC > default);
#   menu [7]->[4] writes it after installing CUDA, so non-default versions (e.g. 13.5) work without
#   relying on a freshly updated system PATH.
#   See build_skill.md for the AI-assistant build guide and troubleshooting.

[CmdletBinding()]
param(
  [string]$ProjectRoot = '',
  [string]$ZigExe = 'D:\building\zig-aarch64-windows-0.17.0\zig.exe',
  [string]$ZigDir = '',
  [string]$Nvcc = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe',
  [string]$VsBuildTools = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
  [int]$Jobs = 0,
  [ValidateSet('all', 'preflight', 'source', 'patches', 'runtime', 'video', 'engine', 'verify')]
  [string]$Stage = 'all',
  [switch]$PreflightOnly,
  [switch]$NoAutoSetup,
  [switch]$InstallZig,
  [switch]$InstallVsBt,
  [switch]$InstallGit,
  [switch]$SkipVideo,
  [switch]$SkipRuntime,
  [switch]$ForceRuntime,
  [switch]$SkipPatches,
  [switch]$NoClean
)

$ErrorActionPreference = 'Stop'
if (-not $ProjectRoot) { $ProjectRoot = $PSScriptRoot }
$Tensorfold = Join-Path $ProjectRoot 'tensorfold'
$Dist = Join-Path $Tensorfold 'dist'
$OptionalLibs = Join-Path $ProjectRoot 'third_party\optional-libs'
$EngineExe = Join-Path $Dist 'native\bin\tensorfold-native.exe'
$TfRepo = 'https://github.com/ashhart/TensorFold.git'
$TfRef = '93a2e93ecebff8aa52b88e58c5dd222516e69c5f'   # v1.2.7, pinned in scripts/config.sh
if ($Jobs -le 0) { $Jobs = [int]${env:NUMBER_OF_PROCESSORS}; if ($Jobs -le 0) { $Jobs = 20 } }

# ---------------------------------------------------------------- ZIG DEPLOY PATH (user-customizable)
# ZIG_DIR is the DIRECTORY that holds zig.exe -- anywhere the user deploys Zig. Resolution
# priority (highest first), evaluated once here so EVERY stage and every later build uses it:
#   1. -ZigExe <path>\zig.exe   explicit full path, wins over everything (escape hatch)
#   2. -ZigDir  <directory>     this run only; recorded into .env_windows once zig is confirmed
#   3. ZIG_DIR environment variable
#   4. ZIG_DIR=<dir> in <ProjectRoot>\.env_windows   (persisted here or by menu [7]/[8])
#   5. the built-in default
function Get-DotEnvValue {
  param([string]$Key)
  $envPath = Join-Path $ProjectRoot '.env_windows'
  if (-not (Test-Path -LiteralPath $envPath)) { return '' }
  $lines = @()
  try { $lines = @(Get-Content -LiteralPath $envPath -Encoding UTF8 -ErrorAction Stop) } catch { return '' }
  foreach ($line in $lines) {
    if ($line -match "^\s*(?:export\s+)?$Key\s*=\s*(.*)$") {
      $v = $Matches[1].Trim()
      if ($v -match '^"([^"]*)"$' -or $v -match "^'([^']*)'$") { $v = $Matches[1] }
      return ($v -replace '#.*$', '').Trim()
    }
  }
  return ''
}
function Set-DotEnvValue {
  # Record KEY=value in .env_windows (replace-or-append). A failing write is a WARNING only:
  # losing the persistence must never kill an otherwise successful build.
  param([string]$Key, [string]$Value)
  $envPath = Join-Path $ProjectRoot '.env_windows'
  $lines = @()
  if (Test-Path -LiteralPath $envPath) {
    try { $lines = @(Get-Content -LiteralPath $envPath -Encoding UTF8 -ErrorAction Stop) } catch { $lines = @() }
  }
  $done = $false
  $out = foreach ($line in $lines) {
    if ($line -match "^\s*(?:export\s+)?$Key\s*=") { if (-not $done) { $done = $true; "$Key=$Value" } else { continue } }
    else { $line }
  }
  $out = @($out)
  if (-not $done) { $out += "$Key=$Value" }
  try {
    [System.IO.File]::WriteAllLines($envPath, $out, (New-Object System.Text.UTF8Encoding($false)))
    Ok "$Key=$Value recorded in .env_windows (later builds use it automatically)"
  } catch {
    Say "WARNING: could not write .env_windows ($($_.Exception.Message)). Set $Key manually if you rely on it."
  }
}
function Resolve-ZigExe {
  param([string]$ZigDirArg, [string]$DefaultExe, [bool]$ZigExeBound)
  if ($ZigExeBound) { return $DefaultExe }
  $dir = $ZigDirArg
  if ([string]::IsNullOrWhiteSpace($dir)) { $dir = [Environment]::GetEnvironmentVariable('ZIG_DIR') }
  if ([string]::IsNullOrWhiteSpace($dir)) { $dir = Get-DotEnvValue 'ZIG_DIR' }
  if ([string]::IsNullOrWhiteSpace($dir)) { return $DefaultExe }
  $dir = $dir.Trim().Trim('"').Trim("'").TrimEnd('\', '/')
  if (-not $dir) { return $DefaultExe }
  try { $dir = [System.IO.Path]::GetFullPath($dir) } catch { }   # relative input -> absolute; leave garbage to Test-Path
  return (Join-Path $dir 'zig.exe')
}
$ZigExe = Resolve-ZigExe -ZigDirArg $ZigDir -DefaultExe $ZigExe -ZigExeBound ($PSBoundParameters.ContainsKey('ZigExe'))
# Captured at script scope: inside Invoke-Preflight, $PSBoundParameters is the FUNCTION's,
# which never contains the script parameters -- reading it there silently breaks persistence.
$script:ZigDirProvided = $PSBoundParameters.ContainsKey('ZigDir')

# ---------------------------------------------------------------- NVCC PATH (same resolution chain as ZIG_DIR)
# Priority (highest first): -Nvcc <full path> > env NVCC > .env_windows NVCC > the default above.
# .env_windows NVCC is written by menu [7]->[4] after a successful CUDA install, which is how a
# non-default CUDA version (e.g. 13.5) is picked up without re-opening the shell for the new PATH.
function Resolve-Nvcc {
  param([string]$NvccArg, [bool]$NvccBound)
  if ($NvccBound) { return $NvccArg }
  $v = [Environment]::GetEnvironmentVariable('NVCC')
  if ([string]::IsNullOrWhiteSpace($v)) { $v = Get-DotEnvValue 'NVCC' }
  if ([string]::IsNullOrWhiteSpace($v)) { return $NvccArg }
  return $v.Trim().Trim('"').Trim("'")
}
$Nvcc = Resolve-Nvcc -NvccArg $Nvcc -NvccBound ($PSBoundParameters.ContainsKey('Nvcc'))

function Say { param([string]$m) Write-Host "[build] $m" }
function Ok   { param([string]$m) Write-Host "  [ OK ] $m" -ForegroundColor Green }
function Miss { param([string]$m) Write-Host "  [MISS] $m" -ForegroundColor Red }
function Want { param([string]$s) ($Stage -eq 'all' -or $Stage -eq $s) }

# ---------------------------------------------------------------- 1. PREFLIGHT / TOOLCHAIN SETUP
# Detection and, when allowed, self-healing of the three required toolchains:
#   - Zig 0.17.0 (aarch64-windows) ....... downloaded + extracted automatically when missing
#   - VS2022 Build Tools native ARM64 .... installed silently via the official bootstrapper when missing
#   - CUDA Toolkit 13.4 (nvcc) ........... NOT installed by this script; menu [7]->[4] runs the
#     official installer silently with elevation, or the operator installs it by hand
# -PreflightOnly  : detect and report only, perform NO download/install (safe diagnostic mode).
# -NoAutoSetup    : detect and fail with instructions, perform NO download/install.
# The operator (not this script's author) is the one who runs it; installs only happen when the
# operator runs the full script without those switches.
function Invoke-Preflight {
  Say "PREFLIGHT - detecting Zig 0.17.0 / VS2022 ARM64 / CUDA 13.4"
  $auto = (-not $PreflightOnly) -and (-not $NoAutoSetup)
  $fail = $false

  # ---- (a) Zig 0.17.0 -------------------------------------------------------------
  # Exceptions handled here (each leaves $fail=true with an actionable message, no crash):
  #   * zig.exe missing            -> auto-download into the resolved deploy dir (or manual hint)
  #   * zig.exe exists but cannot run (corrupt file / wrong arch / blocked by AV)
  #   * download failure (no network / proxy / disk full) -> curl exit code reported
  #   * corrupt zip / unexpected archive layout
  #   * extract or copy blocked (locked files / permissions / read-only target)
  #   * .env_windows not writable -> WARNING only (a lost persistence must not kill a good build)
  $zigUrl = 'https://ziglang.org/download/0.17.0/zig-aarch64-windows-0.17.0.zip'
  if (Test-Path -LiteralPath $ZigExe) {
    $zv = ''
    try { $zv = (& $ZigExe version 2>&1 | Out-String).Trim() } catch { }
    if (-not $zv) {
      Miss "zig.exe exists but cannot run: $ZigExe (corrupt download, wrong architecture, or blocked)"
      Say "Fix: delete the folder and re-run (auto-download), or point ZIG_DIR/-ZigDir at a healthy Zig 0.17.0."
      $fail = $true
    } else {
      Ok "Zig 0.17: $ZigExe (version $zv)"
      if ($zv -ne '0.17.0') { Say "WARNING: expected 0.17.0, found $zv" }
      # -ZigDir given and zig works -> persist it so later builds use this path automatically.
      if ($script:ZigDirProvided) { Set-DotEnvValue 'ZIG_DIR' (Split-Path -Parent $ZigExe) }
    }
  } else {
    Miss "Zig not found: $ZigExe"
    if ((-not $auto) -and (-not $InstallZig)) {
      Say "To install Zig manually: download $zigUrl and extract so zig.exe is at $ZigExe"
      Say "Or deploy Zig anywhere and persist it: menu [7], or ZIG_DIR=<dir> in .env_windows."
      $fail = $true
    } else {
      $zigRoot = Split-Path -Parent $ZigExe
      $zigZip = Join-Path $env:TEMP 'zig-aarch64-windows-0.17.0.zip'
      Say "downloading Zig 0.17.0 -> $zigZip (deploy dir $zigRoot)"
      & curl.exe -sSfL -o $zigZip $zigUrl
      if ($LASTEXITCODE -ne 0) {
        Miss "Zig download failed (curl exit $LASTEXITCODE): $zigUrl"
        Say "Check network/proxy and disk space, then re-run. Manual install is also fine: menu [8] hint above."
        $fail = $true
      } else {
        $extractOk = $true
        try {
          $zipHash = (Get-FileHash -LiteralPath $zigZip -Algorithm SHA256).Hash.ToLowerInvariant()
          Ok "Zig archive sha256=$zipHash"
          $extractTo = Join-Path $env:TEMP 'zig-extract-0.17.0'
          if (Test-Path -LiteralPath $extractTo) { Remove-Item -LiteralPath $extractTo -Recurse -Force }
          Expand-Archive -LiteralPath $zigZip -DestinationPath $extractTo -Force
          $unpacked = Join-Path $extractTo 'zig-aarch64-windows-0.17.0'
          if (-not (Test-Path -LiteralPath $unpacked)) { throw "unexpected Zig archive layout under $extractTo" }
          New-Item -ItemType Directory -Force -Path $zigRoot | Out-Null
          Copy-Item -LiteralPath (Join-Path $unpacked '*') -Destination $zigRoot -Recurse -Force
        } catch {
          Miss "Zig zip extract/copy failed: $($_.Exception.Message)"
          Say "Fix: delete $zigZip (corrupt download) and re-run; if it persists, check permissions/disk space on $zigRoot."
          $extractOk = $false
          $fail = $true
        }
        if ($extractOk) {
          if (Test-Path -LiteralPath $ZigExe) {
            Ok "Zig installed: $ZigExe"
            Set-DotEnvValue 'ZIG_DIR' $zigRoot
          } else { Miss "Zig extract completed but $ZigExe still missing"; $fail = $true }
        }
      }
    }
  }

  # ---- (b) VS2022 Build Tools native ARM64 ---------------------------------------
  $devShell = Join-Path $VsBuildTools 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
  # MSVC target compilers live under bin\<Host>\arm64\ (Hostx64 / Hostarm64), not bin\arm64\.
  $armCl = Get-ChildItem -LiteralPath (Join-Path $VsBuildTools 'VC\Tools\MSVC') -ErrorAction SilentlyContinue |
             ForEach-Object { @((Join-Path $_.FullName 'bin\Hostx64\arm64\cl.exe'),
                                (Join-Path $_.FullName 'bin\Hostarm64\arm64\cl.exe')) } |
             Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
  # Windows SDK (UCRT headers): nvcc's host pass runs cl, which needs
  # Windows Kits\10\Include\<ver>\ucrt\corecrt.h. VSBT can be installed without
  # any SDK; the gap only surfaces later as nvcc C1083 - so detect it here.
  $sdkInc = @('C:\Program Files (x86)\Windows Kits\10\Include', 'C:\Program Files\Windows Kits\10\Include') |
            Where-Object { Test-Path -LiteralPath $_ } |
            ForEach-Object { Get-ChildItem -LiteralPath $_ -Directory -ErrorAction SilentlyContinue } |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'ucrt\corecrt.h') } |
            Sort-Object Name -Descending | Select-Object -First 1
  if ((Test-Path -LiteralPath $devShell) -and $armCl -and $sdkInc) {
    Ok "VS2022 BuildTools native ARM64: $armCl"
    Ok "Windows SDK UCRT headers: $($sdkInc.FullName)"
  } else {
        if ($armCl -and -not $sdkInc) {
      Miss "Windows SDK missing (no Windows Kits\10\Include\*\ucrt\corecrt.h): nvcc host compile would fail with C1083 corecrt.h"
    } else {
      Miss "VS2022 Build Tools native ARM64 tools missing under $VsBuildTools"
    }
    $btExe = 'https://aka.ms/vs/17/release/vs_buildtools.exe'
    $btArgs = @('--quiet', '--wait', '--norestart',
                '--add', 'Microsoft.VisualStudio.Workload.VCTools',
                '--add', 'Microsoft.VisualStudio.Component.VC.Tools.ARM64',
                '--add', 'Microsoft.VisualStudio.Component.Windows11SDK.26100')
    Say "Command to install (requires an elevated prompt):"
    Say "  vs_buildtools.exe $($btArgs -join ' ')"
    if ($auto -or $InstallVsBt) {
      $btLocal = Join-Path $env:TEMP 'vs_buildtools.exe'
      Say "downloading VS Build Tools bootstrapper -> $btLocal"
      & curl.exe -sSfL -o $btLocal $btExe
      if ($LASTEXITCODE -ne 0) { throw "VS Build Tools bootstrapper download failed: $btExe" }
      Say "installing VS2022 ARM64 build tools (elevated silent; accept the UAC prompt)"
      try {
        $p = Start-Process -FilePath $btLocal -ArgumentList $btArgs -Verb RunAs -Wait -PassThru -ErrorAction Stop
        if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) {
          Miss "VS Build Tools installer exited $($p.ExitCode) (3010 = reboot required, acceptable)"; $fail = $true
        } else {
          Ok "VS Build Tools installer exit $($p.ExitCode); reopen this shell so PATH/DevShell refresh"
          $fail = $true   # even on success, require a fresh shell before continuing
          Say "Restart PowerShell and re-run build.ps1 to pick up the new toolchain."
        }
        Remove-Item -LiteralPath $btLocal -Force -ErrorAction SilentlyContinue
      } catch {
        Say "NOT ELEVATED: UAC declined or elevation failed; VS Build Tools not installed."
        Say "Re-run PowerShell as Administrator, or run: vs_buildtools.exe $($btArgs -join ' ')"
        $fail = $true
      }
    } else {
      $fail = $true
    }
  }

  # ---- (c) Git for Windows (winget silent install; includes grep/sed/bash tools) --
  # Only runs when explicitly requested (-InstallGit, wired to menu [7]->[6]); the full
  # build never installs git on its own.
  # PATH refresh: winget updates the MACHINE PATH in the registry, but this process (and
  # every child it spawns) inherited the environment block from menu.bat's session, so
  # Get-Command still misses git in the same menu session. Re-read Machine+User PATH from
  # the registry, refresh this process' block, and re-check -- no shell restart needed.
  if ($InstallGit) {
    $gitCmd = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($gitCmd) {
      Ok "Git already installed: $($gitCmd.Source)"
    } else {
      Say "installing Git for Windows via winget (silent, unattended)"
      $p = Start-Process -FilePath 'winget' -ArgumentList @('install', '--id', 'Git.Git', '--exact', '--silent',
             '--accept-package-agreements', '--accept-source-agreements') -Wait -PassThru
      if ($p.ExitCode -ne 0) { Miss "winget Git install exited $($p.ExitCode)"; $fail = $true }
    }
    if (-not (Get-Command git.exe -ErrorAction SilentlyContinue)) {
      # Refresh the session environment from the registry (Machine + User PATH).
      $machinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
      $userPath    = [Environment]::GetEnvironmentVariable('Path', 'User')
      $env:Path = ($machinePath + ';' + $userPath).Trim(';')
      # Refresh this script's own process block so child powershell processes inherit it.
      $envBlock = [System.Diagnostics.Process]::GetCurrentProcess().StartInfo.EnvironmentVariables
      if ($null -ne $envBlock) { $envBlock['Path'] = $env:Path }
      if (Get-Command git.exe -ErrorAction SilentlyContinue) {
        Ok "Git installed and visible after PATH refresh: $((Get-Command git.exe).Source)"
      } else {
        Ok "Git installed (PATH refresh missed it; git.exe is at C:\Program Files\Git\cmd\git.exe)"
        Say "If the toolchain check still misses git, reopen the menu session once."
        $fail = $true
      }
    } elseif ($gitCmd) {
      Ok "Git already installed: $($gitCmd.Source)"
    } else {
      Ok "Git installed and on PATH: $((Get-Command git.exe).Source)"
    }
    Say "single-tool install mode: complete (skipped other checks)."
    return
  }

  # ---- (d) CUDA Toolkit 13.4 (prompt only, never install) -------------------------
  if (Test-Path -LiteralPath $Nvcc) {
    Ok "CUDA 13.4 nvcc: $Nvcc"
  } else {
    Miss "CUDA Toolkit 13.4 nvcc not found: $Nvcc"
    Say "CUDA is NOT installed automatically. Install the native ARM64 GA build from:"
    Say "  https://developer.nvidia.com/cuda-13-4-3-download-archive?target_os=Windows&target_arch=arm64&target_version=11&target_type=exe_local"
    Say "Installer: cuda_13.4.3_windows_arm64.exe (GA, ~3.5 GB; reboot, then re-run build.ps1)."
    $fail = $true
  }

  # ---- generic PATH tools ---------------------------------------------------------
  foreach ($t in @('git', 'python', 'curl', 'tar')) {
    if (Get-Command $t -ErrorAction SilentlyContinue) { Ok "$t on PATH" }
    elseif ($t -eq 'git') {
      Miss "git not on PATH"
      Say "Fix from the menu: [7] -> [6] Git for Windows (winget silent install). Then reopen this shell."
      Say "Manual fix: winget install --id Git.Git --exact --silent --accept-package-agreements --accept-source-agreements"
      $fail = $true
    }
    else { Miss "$t not on PATH"; $fail = $true }
  }

  # Single-tool install modes: report only the requested tool and skip generic checks.
  if ($InstallZig -or $InstallVsBt) {
    if ($InstallZig) {
      if (Test-Path -LiteralPath $ZigExe) { Ok "Zig 0.17 installed: $ZigExe" } else { Miss "Zig install did not produce $ZigExe"; $fail = $true }
    }
    if ($InstallVsBt) {
      $devShell2 = Join-Path $VsBuildTools 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
      $armCl2 = Get-ChildItem -LiteralPath (Join-Path $VsBuildTools 'VC\Tools\MSVC') -ErrorAction SilentlyContinue |
                 ForEach-Object { @((Join-Path $_.FullName 'bin\Hostx64\arm64\cl.exe'), (Join-Path $_.FullName 'bin\Hostarm64\arm64\cl.exe')) } |
                 Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
      if ((Test-Path -LiteralPath $devShell2) -and $armCl2) { Ok "VS2022 BuildTools native ARM64: $armCl2" } else { Miss "VS Build Tools still missing under $VsBuildTools"; $fail = $true }
    }
    Say "single-tool install mode: complete (skipped other checks)."
    return
  }
  if ($PreflightOnly) {
    Say "PreflightOnly: detection complete (no download/install performed)."
    return
  }
  if ($fail) { throw "Preflight failed. See build_skill.md for details. CUDA and VS admin rights require operator action." }
  Ok "Preflight passed"
}

# ---------------------------------------------------------------- 2. SOURCE
function Invoke-Source {
  # Git's "dubious ownership" guard fires whenever the checkout was cloned by a
  # different account (or the ACL owner got rewritten by a system reset), which kills
  # every git call here. Mark the checkout as trusted before any git operation runs.
  if (Test-Path -LiteralPath (Join-Path $Tensorfold '.git')) {
    & git config --global --add safe.directory $Tensorfold 2>$null
  }
  if (Test-Path -LiteralPath (Join-Path $Tensorfold 'build.zig')) {
    Say "TensorFold source already present at $Tensorfold"
  } else {
    Say "fetching TensorFold $TfRef into $Tensorfold"
    New-Item -ItemType Directory -Force -Path $Tensorfold | Out-Null
    $git = (Get-Command git.exe -ErrorAction Stop).Source
    & $git -C $Tensorfold init -q
    & $git -C $Tensorfold remote remove origin 2>$null
    & $git -C $Tensorfold remote add origin $TfRepo
    & $git -C $Tensorfold fetch -q --depth 1 origin $TfRef
    if ($LASTEXITCODE -ne 0) { throw "failed to fetch TensorFold $TfRef" }
    & $git -C $Tensorfold checkout -q --detach FETCH_HEAD
    & $git -C $Tensorfold config core.autocrlf false
  }
  $head = (& git -C $Tensorfold rev-parse HEAD)
  if (-not $head) {
    throw "git rev-parse failed in $Tensorfold (run: git config --global --add safe.directory $Tensorfold)"
  }
  $head = $head.Trim()
  if ($head -ne $TfRef) { Say "WARNING: checkout is $head, recipe patches target $TfRef" }
  Ok "TensorFold $head"
}

# ---------------------------------------------------------------- 3. PATCHES
function Invoke-Patches {
  if ($SkipPatches) { Say 'patches skipped (-SkipPatches)'; return }
  # apply-patches.ps1 is a PowerShell script: its failures surface as thrown exceptions,
  # NOT through $LASTEXITCODE (that only reflects the last native command, often stale 0).
  # Let exceptions propagate; ErrorActionPreference=Stop makes them fatal here.
  & (Join-Path $PSScriptRoot 'scripts\apply-patches.ps1') -Tensorfold $Tensorfold
  Ok 'Windows patches applied'
}

# ---------------------------------------------------------------- 4. RUNTIME (non-GPL DLLs)
# Download each pinned archive, extract the one DLL we need by globbing inside it, and write it
# to third_party\optional-libs under the name the engine expects. Extraction happens in a temp
# dir via python stdlib (zipfile/tarfile) or Windows tar.exe - no package install.
function Invoke-Runtime {
  Say "RUNTIME - fetching non-GPL runtime DLLs into $OptionalLibs"
  New-Item -ItemType Directory -Force -Path $OptionalLibs | Out-Null
  $tmp = Join-Path $ProjectRoot '.work\runtime-dl'
  New-Item -ItemType Directory -Force -Path $tmp | Out-Null
  # Preflight checks `python`, so resolve the actual command the same way; python.exe
  # alone misses installs that only expose `python` (Microsoft Store / some venv shims).
  $pythonCmd = Get-Command python.exe -ErrorAction SilentlyContinue
  if (-not $pythonCmd) { $pythonCmd = Get-Command python -ErrorAction SilentlyContinue }
  if (-not $pythonCmd) { throw 'python not found on PATH (needed to extract runtime DLLs)' }
  $python = $pythonCmd.Source
  $extractPy = Join-Path $tmp 'extract.py'
  # PY: archive path, dest path, case-insensitive glob of the member to find
  @'
import sys, os, glob, shutil, zipfile, tarfile, tempfile
arc, dest, pattern = sys.argv[1], sys.argv[2], sys.argv[3]
work = tempfile.mkdtemp(prefix="tf-extract-")
try:
    if zipfile.is_zipfile(arc):
        with zipfile.ZipFile(arc) as z: z.extractall(work)
    elif tarfile.is_tarfile(arc):
        with tarfile.open(arc) as t:
            try: t.extractall(work, filter="data")
            except TypeError: t.extractall(work)
    else:
        print("UNSUPPORTED_ARCHIVE", arc); sys.exit(2)
    hits = [p for p in glob.glob(os.path.join(work, "**", pattern), recursive=True)
            if os.path.basename(p).lower().endswith(".dll")]
    if not hits:
        print("MEMBER_NOT_FOUND", pattern); sys.exit(3)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(hits[0], dest)
    print("EXTRACTED", os.path.basename(hits[0]), "->", dest)
finally:
    shutil.rmtree(work, ignore_errors=True)
'@ | Set-Content -LiteralPath $extractPy -Encoding ascii

  # Name = target DLL; Url = pinned upstream; Pattern = glob inside the archive.
  $items = @(
    @{ Name='turbojpeg.dll'; Pattern='turbojpeg*.dll';
       Url='https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.1/libjpeg-turbo-3.1.1-vc-arm64.exe' },
    @{ Name='pdfium.dll'; Pattern='pdfium.dll';
       Url='https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/7725/pdfium-win-arm64.tgz' },
    @{ Name='tfgrammar.dll'; Pattern='*.dll';
       Url='https://files.pythonhosted.org/packages/52/55/b78d9b56b7af04c8af8ab58e6d18c5977fd577b649b5caf698337af95b75/xgrammar-0.2.8-cp312-cp312-win_arm64.whl' },
    @{ Name='libwebpdecoder.dll'; Pattern='libwebpdecoder*.dll';
       Url='https://files.pythonhosted.org/packages/a5/78/16864f1aa2c3ac5017f15132b85c6d3c74bb85caca8c45ce836ad30dfe20/av-19.0.1-cp312-abi3-win_arm64.whl' }
  )

  foreach ($it in $items) {
    $dest = Join-Path $OptionalLibs $it.Name
    if ((Test-Path -LiteralPath $dest) -and (-not $ForceRuntime)) { Ok "$($it.Name) already present"; continue }
    $archive = Join-Path $tmp ([System.IO.Path]::GetFileName($it.Url))
    if (-not (Test-Path -LiteralPath $archive)) {
      Say "downloading $($it.Name) from $($it.Url)"
      & curl.exe -sSfL -o $archive $it.Url
      if ($LASTEXITCODE -ne 0) { throw "download failed: $($it.Url)" }
    }
    $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    Say "archive sha256=$hash  $($it.Name)"
    & $python $extractPy $archive $dest $it.Pattern
    if ($LASTEXITCODE -ne 0) { throw "extract failed for $($it.Name) (see error above)" }
    Ok "$($it.Name) -> $dest"
  }

  # libsharpyuv must also sit next to the executable; PyAV ships it beside libwebpdecoder.
  $sharpyuv = Join-Path $OptionalLibs 'libsharpyuv.dll'
  if (-not (Test-Path -LiteralPath $sharpyuv)) {
    $avWheel = Join-Path $tmp 'av-19.0.1-cp312-abi3-win_arm64.whl'
    if (Test-Path -LiteralPath $avWheel) {
      & $python $extractPy $avWheel $sharpyuv 'libsharpyuv*.dll'
      if ($LASTEXITCODE -eq 0) { Ok "libsharpyuv.dll extracted" }
    }
  }
  Ok "runtime DLL inventory:"
  Get-ChildItem -LiteralPath $OptionalLibs -Filter '*.dll' | ForEach-Object {
    Write-Host ("    {0,-24} {1,10} bytes" -f $_.Name, $_.Length)
  }
}

# ---------------------------------------------------------------- 5. VIDEO (native)
function Invoke-Video {
  if ($SkipVideo) { Say 'video stage skipped (-SkipVideo)'; return }
  # Hashtable splatting, not array splatting: PowerShell binds an ARRAY splat (@vargs)
  # by POSITION (about_Splatting), so '-ZigExe <path>' landed in -Jobs as a positional
  # string and every video-stage run died at parameter binding. A hashtable binds by name.
  $vargs = @{ ProjectRoot = $ProjectRoot; ZigExe = $ZigExe; Jobs = $Jobs }
  & (Join-Path $PSScriptRoot 'scripts\build-gpl-video.ps1') @vargs
  Ok 'FFmpeg video stack assembled natively (wheel DLLs + source headers + zig dlltool import libs)'
}

# ---------------------------------------------------------------- 6. ENGINE (+ install DLLs into dist)
function Invoke-Engine {
  $eargs = @{ ZigExe = $ZigExe; Nvcc = $Nvcc; VsBuildTools = $VsBuildTools; Jobs = $Jobs }
  if ($NoClean) { $eargs['NoClean'] = $true }
  if ($SkipPatches) { $eargs['SkipPatches'] = $true }
  if ($SkipVideo) { $eargs['SkipVideo'] = $true }
  & (Join-Path $PSScriptRoot 'scripts\build.ps1') @eargs
  if (-not (Test-Path -LiteralPath $EngineExe)) { throw "engine build finished but $EngineExe is missing" }
  Ok "engine: $EngineExe"
}

# ---------------------------------------------------------------- 7. VERIFY
function Invoke-Verify {
  Say 'VERIFY - engine PE architecture, runtime DLLs, capabilities'
  if (-not (Test-Path -LiteralPath $EngineExe)) { throw "engine missing: $EngineExe" }
  $bytes = [System.IO.File]::ReadAllBytes($EngineExe)
  $pe = [BitConverter]::ToInt32($bytes, 0x3c)
  $machine = [BitConverter]::ToUInt16($bytes, $pe + 4)
  if ($machine -ne 0xaa64) { throw "engine is not ARM64 (machine=0x$($machine.ToString('x4')))" }
  Ok "engine PE machine = ARM64 (0xaa64)"
  $lib = Join-Path $Dist 'native\lib'
  foreach ($name in @('turbojpeg.dll', 'pdfium.dll', 'tfgrammar.dll', 'libwebpdecoder.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $lib $name))) { Miss "runtime DLL not installed in dist: $name" }
  }
  # Capture first, then check the exit code: if the engine crashes, ConvertFrom-Json would
  # try to parse empty/partial output and throw a confusing parse error instead of the real one.
  $capsText = & $EngineExe capabilities --json 2>&1
  if ($LASTEXITCODE -ne 0) { throw "capabilities --json failed (exit $LASTEXITCODE): $($capsText -join ' ')" }
  $caps = $capsText | ConvertFrom-Json
  Ok "engine=$($caps.engine) version=$($caps.version) chip=$($caps.chip) backends=$($caps.backends)"
}

# ---------------------------------------------------------------- dispatch
if ($PreflightOnly -or $Stage -eq 'preflight') { Invoke-Preflight; return }
Invoke-Preflight
if (Want 'source')   { Invoke-Source }
if (Want 'patches')  { Invoke-Patches }
if (Want 'runtime' -and -not $SkipRuntime) { Invoke-Runtime }
if (Want 'video')    { Invoke-Video }
if (Want 'engine')   { Invoke-Engine }
if (Want 'verify')   { Invoke-Verify }
Say 'OK - Windows ARM64 NVFP4 recipe rebuilt from source'
