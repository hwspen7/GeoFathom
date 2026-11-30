[CmdletBinding()]
param(
    [string]$Previous = "",
    [string]$PriorValidation = "",
    [string]$Destination = "",
    [int]$TrainingChips = 48,
    [int]$Epochs = 1,
    [switch]$DiagnoseFrozen
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (!$Previous) {
    $latest = Get-ChildItem "data" -Directory -Filter "building-recovery-*" |
        Where-Object { Test-Path (Join-Path $_.FullName "frozen.json") } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$latest) { throw "Provide completed previous frozen.json" }
    $Previous = Join-Path $latest.FullName "frozen.json"
}
if (!$PriorValidation) {
    $latest = Get-ChildItem "data" -Directory -Filter "building-selection-*" |
        Where-Object { Test-Path (Join-Path $_.FullName "validation.json") } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$latest) { throw "Provide previous selection validation.json" }
    $PriorValidation = Join-Path $latest.FullName "validation.json"
}
if (!$Destination) { $Destination = "data/building-visual-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
$prior = Get-Content $Previous -Raw | ConvertFrom-Json
$Baseline = "data/building-urban48-upgrade/four-model-studies/$($prior.historical)/report.json"
$plan = "data/building-urban48-upgrade/plans/$($prior.plan).json"
$diagnostic = Join-Path (Split-Path -Parent $Previous) "audit/diagnostic.json"
$action = "all"
if (Test-Path (Join-Path $Destination "validation.json")) { $action = "score" }
$arguments = @("scripts/building_visual_study.py",$action,"--destination",$Destination,
    "--training-chips","$TrainingChips","--epochs","$Epochs","--previous",$Previous,
    "--prior-validation",$PriorValidation,"--diagnostic",$diagnostic,"--baseline-report",$Baseline,"--plan",$plan,"--authorized")
if ($DiagnoseFrozen) { $arguments += "--diagnose-frozen" }
& conda run --no-capture-output -n geofathom-dino python -u @arguments
if ($LASTEXITCODE -ne 0) { throw "Visual pilot failed; existing models and pretrained feature cache are preserved." }
Write-Host "Reports: $Destination"
