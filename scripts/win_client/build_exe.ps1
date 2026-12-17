<#
.SYNOPSIS
  Build standalone Windows desktop client `d:\数据\client_exe\智晤圆桌客户端.exe` via PyInstaller.
.DESCRIPTION
  Generates a clean multi-size `.ico` icon (if Pillow is installed), builds a single-file
  windowed executable (`--onefile --windowed`) bundling `paramiko`, `cryptography`, and `requests`
  with ZERO embedded credentials, and cleans temporary PyInstaller build artifacts.
#>
param(
    [string]$OutDir = "",
    [switch]$KeepBuildDir
)

$ErrorActionPreference = "Stop"

$ScriptDir = (Resolve-Path $PSScriptRoot).Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "client_exe"
}
$EntryScript = Join-Path $ScriptDir "zhiwu_client_app.py"
$WorkDir = Join-Path $env:TEMP "zhiwu_client_pyinstaller_build"
$SpecDir = Join-Path $WorkDir "spec"
$IconPath = Join-Path $WorkDir "zhiwu_client.ico"
$AppName = "智晤圆桌客户端"

if (-not (Test-Path $EntryScript)) {
    throw "Missing entry script: $EntryScript"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
New-Item -ItemType Directory -Force -Path $SpecDir | Out-Null

# Generate a crisp modern icon via Pillow if available (optional, zero failure if absent)
$iconArg = @()
$genIconCode = @"
from pathlib import Path
from PIL import Image, ImageDraw
img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)
draw.rounded_rectangle((12, 12, 244, 244), radius=54, fill=(37, 99, 235, 255))
draw.ellipse((46, 46, 210, 210), outline=(255, 255, 255, 235), width=16)
draw.ellipse((98, 98, 158, 158), fill=(255, 255, 255, 255))
for cx, cy in ((128, 54), (202, 128), (128, 202), (54, 128)):
    draw.ellipse((cx-14, cy-14, cx+14, cy+14), fill=(191, 219, 254, 255))
img.save(r"$IconPath", format="ICO", sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
"@
try {
    python -c $genIconCode 2>$null
    if (Test-Path $IconPath) {
        $iconArg = @("--icon", $IconPath)
        Write-Host "[build_exe] Generated desktop icon: $IconPath" -ForegroundColor Cyan
    }
} catch { }

$pyiArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--onefile",
    "--windowed",
    "--name", $AppName,
    "--distpath", $OutDir,
    "--workpath", (Join-Path $WorkDir "work"),
    "--specpath", $SpecDir,
    "--collect-submodules", "paramiko",
    "--collect-submodules", "cryptography",
    "--hidden-import", "paramiko",
    "--hidden-import", "requests",
    "--hidden-import", "charset_normalizer",
    "--hidden-import", "idna",
    "--hidden-import", "urllib3",
    "--hidden-import", "certifi",
    "--exclude-module", "torch",
    "--exclude-module", "transformers",
    "--exclude-module", "numpy",
    "--exclude-module", "scipy",
    "--exclude-module", "sklearn",
    "--exclude-module", "pandas",
    "--exclude-module", "matplotlib",
    "--exclude-module", "PyQt5",
    "--exclude-module", "PySide6"
) + $iconArg + @($EntryScript)

Write-Host "[build_exe] Building $OutDir\$AppName.exe ..." -ForegroundColor Cyan
& python @pyiArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

$BuiltExe = Join-Path $OutDir "$AppName.exe"
if (-not (Test-Path $BuiltExe)) {
    throw "Expected output executable not found: $BuiltExe"
}

$sizeMB = [math]::Round((Get-Item $BuiltExe).Length / 1MB, 2)
Write-Host "[build_exe] SUCCESS: $BuiltExe ($sizeMB MB)" -ForegroundColor Green

if (-not $KeepBuildDir) {
    Remove-Item -Path $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
}
