[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$PreviousCampaign,
      [string]$ModelId='local-saluki', [ValidateRange(1,100)][int]$Count=100,
      [int]$Seed=42, [ValidateSet("auto","model_generated")][string]$PlanningMode="model_generated", [switch]$DistinctRegions, [switch]$Execute,
      [switch]$UseRunningApi)
$ErrorActionPreference='Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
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
& $python -m pytest -q tests/research/test_research_structured_output.py tests/research/test_research_transport_regression.py tests/research/test_research_runtime.py tests/research/test_research_source_preparation.py tests/research/test_research_evidence_agent.py tests/research/test_research_live_replay.py tests/research/test_research_declared_protocol.py tests/research/test_research_agent.py
if ($LASTEXITCODE -ne 0) { throw 'LLM research regression failed.' }
if (!$UseRunningApi) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\tooling\launchers\Local-Research.ps1' -Mode Start
    if ($LASTEXITCODE -ne 0) { throw 'API startup failed; close older server windows.' }
}
$out="build\live-research-replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
$arguments=@('-u','-m','tooling.research_live_replay','--campaign',$previous,'--output',$out,'--model-id',$ModelId,'--count',"$Count",'--seed',"$Seed",'--planning-mode',$PlanningMode)
if ($DistinctRegions) { $arguments+='--distinct-regions' }
if ($Execute) { $arguments+='--execute' }
& $python @arguments
$code=$LASTEXITCODE
Write-Host "Evidence directory: $out"
exit $code
