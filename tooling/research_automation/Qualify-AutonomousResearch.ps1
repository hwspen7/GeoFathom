[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$PreviousCampaign,
      [string]$ModelId='local-saluki', [string]$Manifest='',
      [ValidateRange(0,3)][int]$FollowupRounds=2,
      [switch]$Execute, [switch]$UseRunningApi, [string]$OutputDirectory='')
$ErrorActionPreference='Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
if (!$Execute) { throw 'Specify -Execute to authorize actual source downloads and bounded scientific computation.' }
$previous=(Resolve-Path -LiteralPath $PreviousCampaign).Path
$python=(Resolve-Path '.venv\Scripts\python.exe').Path
$env:GEOFATHOM_NATIVE_LIBRARY=(Resolve-Path 'build/native-cartography-cuda/Release/geofathom_native.dll').Path
$env:GEOFATHOM_REQUIRE_NATIVE='1'
$env:GEOFATHOM_LOCAL_RASTER_IMPORT='1'
$env:MPLBACKEND='Agg'
if (!$env:GEOFATHOM_MODEL_ADMIN_TOKEN) {
    if ($UseRunningApi) { throw 'Existing API requires its original administrator token.' }
    $env:GEOFATHOM_MODEL_ADMIN_TOKEN=[Guid]::NewGuid().ToString('N')+[Guid]::NewGuid().ToString('N')
}
& $python -m pytest -q tests/research/test_research_mission.py tests/research/test_research_source_preparation.py tests/research/test_research_source_orchestration.py tests/imagery/test_oisst_archive.py tests/imagery/test_public_dem.py tests/imagery/test_provider_health.py tests/research/test_research_source_alternatives.py tests/lidar/test_lidar_inventory.py tests/lidar/test_noaa_lidar_sources.py tests/lidar/test_regional_lidar_sources.py tests/lidar/test_dnr_lidar_sources.py tests/lidar/test_research_lidar_reconciliation.py tests/research/test_research_optical_composite.py tests/lidar/test_research_lidar_mosaic.py tests/imagery/test_trusted_sources.py tests/research/test_research_transport_regression.py tests/research/test_research_agent.py
if ($LASTEXITCODE -ne 0) { throw 'Autonomous research regression failed.' }
if (!$UseRunningApi) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\tooling\launchers\Local-Research.ps1' -Mode Start
    if ($LASTEXITCODE -ne 0) { throw 'API startup failed; close older server windows.' }
}
$out=if ($OutputDirectory) { [IO.Path]::GetFullPath($OutputDirectory) } else { "build\autonomous-research-$(Get-Date -Format yyyyMMdd-HHmmss)" }
if (Test-Path -LiteralPath $out) { throw "Refusing to overwrite mission evidence: $out" }
$arguments=@('-u','-m','tooling.research_mission_blind','--campaign',$previous,'--output',$out,'--model-id',$ModelId,'--followup-rounds',"$FollowupRounds",'--execute')
if ($Manifest) { $arguments+=@('--manifest',(Resolve-Path -LiteralPath $Manifest).Path) }
& $python @arguments
$code=$LASTEXITCODE
Write-Host "Evidence directory: $out"
exit $code
