param(
    [string]$ImagePath,
    [string]$DepthPath,
    [string]$IrPath
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }
& powershell -ExecutionPolicy Bypass -File '.\scripts\setup_models.ps1'
if ($LASTEXITCODE -ne 0) { throw 'Model setup failed' }
$serviceToken = ((Get-Content '.env' | Where-Object { $_ -match '^SERVICE_TOKEN=' }) -split '=', 2)[1]
if ([string]::IsNullOrWhiteSpace($serviceToken)) { throw '.env is missing SERVICE_TOKEN' }

docker compose up -d --build
try {
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        try { Invoke-RestMethod 'http://localhost:8100/ready' -TimeoutSec 3 | Out-Null; $ready = $true; break } catch { Start-Sleep -Seconds 2 }
    }
    if (-not $ready) { docker compose logs; throw 'AI service did not become ready' }
    Invoke-RestMethod 'http://localhost:8100/health'
    $headers = @{ Authorization = "Bearer $serviceToken" }
    Invoke-RestMethod 'http://localhost:8100/internal/v1/models' -Headers $headers
    if ($ImagePath) {
        $contentType = switch ([IO.Path]::GetExtension($ImagePath).ToLowerInvariant()) {
            '.png' { 'image/png' }
            '.webp' { 'image/webp' }
            default { 'image/jpeg' }
        }
        curl.exe -sS -X POST 'http://localhost:8100/v1/faces/analyze' -H "Authorization: Bearer $serviceToken" -H "Content-Type: $contentType" --data-binary "@$ImagePath"
    }
    if ($ImagePath -and $DepthPath -and $IrPath) {
        curl.exe -sS -X POST 'http://localhost:8100/v1/faces/analyze-rgbd' -H "Authorization: Bearer $serviceToken" -F "rgb=@$ImagePath;type=$contentType" -F "depth=@$DepthPath;type=image/png" -F "ir=@$IrPath;type=image/png"
    }
} finally {
    docker compose down
}
