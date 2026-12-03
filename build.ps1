param(
    [Parameter(Mandatory = $true)][string]$Src,
    [Parameter(Mandatory = $true)][string]$Out
)

$ErrorActionPreference = "Stop"

# Prefer g++ when it is on PATH (same toolchain family as the judge).
$gpp = Get-Command g++ -ErrorAction SilentlyContinue
if ($gpp) {
    & $gpp.Source -O2 -std=c++17 -o $Out $Src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "built with $($gpp.Source) -> $Out"
    exit 0
}

# Fall back to MSVC.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
}
if (-not (Test-Path $vswhere)) {
    throw "Neither g++ nor vswhere.exe was found. Install MinGW-w64 or Visual Studio C++ tools."
}
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ tools not found." }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found: $vcvars" }

$srcFull = (Resolve-Path $Src).Path
$outFull = [System.IO.Path]::GetFullPath($Out)
$obj = Join-Path $env:TEMP ("sakura_" + [Guid]::NewGuid().ToString("N") + ".obj")

$cmd = "`"$vcvars`" >nul 2>&1 && cl /nologo /O2 /std:c++17 /EHsc /utf-8 /W3 `"$srcFull`" /Fe:`"$outFull`" /Fo:`"$obj`""
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "built with MSVC -> $Out"
