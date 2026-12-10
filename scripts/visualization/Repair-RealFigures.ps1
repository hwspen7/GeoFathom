[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$PreviousCampaign)
$ErrorActionPreference='Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$previous=(Resolve-Path -LiteralPath $PreviousCampaign).Path
$python=(Resolve-Path '.venv\Scripts\python.exe').Path
$env:GEOFATHOM_NATIVE_LIBRARY=(Resolve-Path 'build/native-cartography-cuda/Release/geofathom_native.dll').Path
$env:GEOFATHOM_REQUIRE_NATIVE='1'
$env:GEOFATHOM_LOCAL_RASTER_IMPORT='1'
$env:GEOFATHOM_ATLAS_NUMERIC_BACKEND='cpp'
$env:MPLBACKEND='Agg'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
if (!$env:GEOFATHOM_MODEL_ADMIN_TOKEN) {
    $env:GEOFATHOM_MODEL_ADMIN_TOKEN=[Guid]::NewGuid().ToString('N')+[Guid]::NewGuid().ToString('N')
}
& $python -m pytest -q tests/research/test_research_public_sources.py tests/visualization/test_research_figure_library.py
if ($LASTEXITCODE -ne 0) { throw 'Scientific figure regression failed.' }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\scripts\launchers\Local-Research.ps1' -Mode Start
if ($LASTEXITCODE -ne 0) { throw 'GeoFathom startup failed; close earlier server windows.' }
$out="build\sst-multiscale-recovery-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $python -u -m scripts.recover_multiscale_figures --previous $previous --output $out
$code=$LASTEXITCODE
Write-Host "Recovery evidence directory: $out"
Write-Host "Combined figure coverage: $previous\complete-figure-qualification\coverage.json"
exit $code
