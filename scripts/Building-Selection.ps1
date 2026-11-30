[CmdletBinding()]
param(
    [string]$Previous = "",
    [string]$Destination = "",
    [string]$Diagnostic = "",
    [int]$TrainingChips = 96,
    [switch]$UseNative,
    [switch]$CaptureNative
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (!$Previous) {
    $latest = Get-ChildItem "data" -Directory -Filter "building-recovery-*" |
        Where-Object { Test-Path (Join-Path $_.FullName "frozen.json") } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$latest) { throw "Pass -Previous with your completed frozen.json path." }
    $Previous = Join-Path $latest.FullName "frozen.json"
}
if (!$Destination) { $Destination = "data/building-selection-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
$previousReport = Get-Content $Previous -Raw | ConvertFrom-Json
$Baseline = "data/building-urban48-upgrade/four-model-studies/$($previousReport.historical)/report.json"
$plan = "data/building-urban48-upgrade/plans/$($previousReport.plan).json"
$action = "all"
if (Test-Path (Join-Path $Destination "selector.json")) { $action = "score" }
$arguments = @("scripts/building_selection_study.py",$action,"--destination",$Destination,
    "--training-chips","$TrainingChips","--previous",$Previous,"--baseline-report",$Baseline,"--plan",$plan)
if ($Diagnostic) { $arguments += @("--diagnostic",$Diagnostic) }
if ($UseNative -or $CaptureNative) { $arguments += @("--native-checkpoint","data/native-instance-training") }
if ($CaptureNative) { $arguments += "--capture-native" }
& conda run --no-capture-output -n geofathom-dino python -u @arguments
if ($LASTEXITCODE -ne 0) { throw "Selection study failed; previous weights and caches are unchanged." }
Write-Host "Reports: $Destination"
