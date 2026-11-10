$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelsRoot = Join-Path $repoRoot 'models'
$packName = if ($env:MODEL_NAME) { $env:MODEL_NAME } else { 'antelopev2' }
if ($packName -ne 'antelopev2') { throw "This installer currently supports antelopev2. Set MODEL_NAME=antelopev2 in .env." }
$packRoot = Join-Path $modelsRoot $packName
$archive = Join-Path ([System.IO.Path]::GetTempPath()) "$packName.zip"
$url = "https://github.com/deepinsight/insightface/releases/download/model-zoo/$packName.zip"
$expectedSha256 = '8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5'

New-Item -ItemType Directory -Force -Path $modelsRoot | Out-Null
if ((Test-Path (Join-Path $packRoot 'scrfd_10g_bnkps.onnx')) -and (Test-Path (Join-Path $packRoot 'glintr100.onnx'))) { Write-Host "$packName is already installed at $packRoot"; exit 0 }
Write-Host "Downloading official InsightFace $packName package..."
Invoke-WebRequest -Uri $url -OutFile $archive
$actualSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLowerInvariant()
if ($actualSha256 -ne $expectedSha256) { throw "Model archive checksum mismatch: $actualSha256" }

$extractRoot = Join-Path ([System.IO.Path]::GetTempPath()) ($packName + '_extract_' + [guid]::NewGuid())
try {
    Expand-Archive -LiteralPath $archive -DestinationPath $extractRoot -Force
    $detector = Get-ChildItem -LiteralPath $extractRoot -Filter 'scrfd_10g_bnkps.onnx' -Recurse | Select-Object -First 1
    $recognizer = Get-ChildItem -LiteralPath $extractRoot -Filter 'glintr100.onnx' -Recurse | Select-Object -First 1
    if ($null -eq $detector -or $null -eq $recognizer) { throw 'Archive is missing scrfd_10g_bnkps.onnx or glintr100.onnx' }
    New-Item -ItemType Directory -Force -Path $packRoot | Out-Null
    Copy-Item $detector.FullName (Join-Path $packRoot 'scrfd_10g_bnkps.onnx') -Force
    Copy-Item $recognizer.FullName (Join-Path $packRoot 'glintr100.onnx') -Force
    Write-Host "Installed $packName at $packRoot"
} finally {
    Remove-Item $archive -Force -ErrorAction SilentlyContinue
    Remove-Item $extractRoot -Recurse -Force -ErrorAction SilentlyContinue
}
