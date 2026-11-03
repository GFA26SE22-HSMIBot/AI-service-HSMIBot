$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelsRoot = Join-Path $repoRoot 'models'
$packRoot = Join-Path $modelsRoot 'buffalo_sc'
$archive = Join-Path ([System.IO.Path]::GetTempPath()) 'buffalo_sc.zip'
$url = 'https://drive.usercontent.google.com/download?id=19I-MZdctYKmVf3nu5Da3HS6KH5LBfdzG&export=download&confirm=t'

New-Item -ItemType Directory -Force -Path $modelsRoot | Out-Null
if ((Test-Path (Join-Path $packRoot 'det_500m.onnx')) -and (Test-Path (Join-Path $packRoot 'w600k_mbf.onnx'))) {
    Write-Host "buffalo_sc is already installed at $packRoot"
    exit 0
}

Write-Host 'Downloading official InsightFace buffalo_sc package...'
Invoke-WebRequest -Uri $url -OutFile $archive
if (-not (Test-Path $archive) -or (Get-Item $archive).Length -lt 1000000) {
    throw 'Download did not produce a valid model archive. Open the official InsightFace link manually: https://drive.google.com/file/d/19I-MZdctYKmVf3nu5Da3HS6KH5LBfdzG/view'
}

$extractRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('buffalo_sc_extract_' + [guid]::NewGuid())
Expand-Archive -LiteralPath $archive -DestinationPath $extractRoot -Force
$detector = Get-ChildItem -LiteralPath $extractRoot -Filter 'det_500m.onnx' -Recurse | Select-Object -First 1
$recognizer = Get-ChildItem -LiteralPath $extractRoot -Filter 'w600k_mbf.onnx' -Recurse | Select-Object -First 1
if ($null -eq $detector -or $null -eq $recognizer) { throw 'Archive is missing det_500m.onnx or w600k_mbf.onnx' }

New-Item -ItemType Directory -Force -Path $packRoot | Out-Null
Copy-Item $detector.FullName (Join-Path $packRoot 'det_500m.onnx') -Force
Copy-Item $recognizer.FullName (Join-Path $packRoot 'w600k_mbf.onnx') -Force
Remove-Item $archive -Force -ErrorAction SilentlyContinue
Remove-Item $extractRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Installed buffalo_sc at $packRoot"
