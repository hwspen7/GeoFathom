[CmdletBinding()]
param(
    [string]$Work = "data/building-proposal-learning",
    [string]$Dataset = "data/building-training-expanded/dataset.json",
    [string]$Baseline = "data/building-urban48-upgrade/four-model-studies/71bed99f234188b8afa2a758e846a1993d6a3a1294ebc740ebf1bde9d94425f9/report.json",
    [string]$Output = "",
    [switch]$UseNativeCache,
    [switch]$PreflightOnly
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (!$Output) { $Output = "data/building-recovery-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
if (Test-Path $Output) { throw "Fresh recovery output directory required" }
$trained = Join-Path $Work "trained"
$eval = Join-Path $Work "evaluation"
if (!(Test-Path (Join-Path $trained "report.json"))) {
    throw "Original training report is not complete. Preserve the running task."
}
$old = Get-Content $Baseline -Raw | ConvertFrom-Json
$plan = "data/building-urban48-upgrade/plans/$($old.parent_plan).json"
$models = @("sam3","hisup","polyworld")
foreach ($model in $models) {
    if (!(Test-Path (Join-Path $eval "$model/completed.json"))) {
        throw "Missing completed frozen inference for $model. No automatic recapture."
    }
}
function Run-Python {
    param([string[]]$Arguments)
    & conda run --no-capture-output -n geofathom-dino python -u @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Recovery stage failed; all existing captures and weights are preserved." }
}
New-Item -ItemType Directory -Path $Output | Out-Null
$arguments = @("scripts/building_frozen_recovery.py","--baseline-report",$Baseline,"--plan",$plan,
    "--workspace",$eval,"--proposal-checkpoint",$trained,"--report",(Join-Path $Output "frozen.json"),
    "--models") + $models
if ($UseNativeCache) {
    $arguments += @("--native-checkpoint","data/native-instance-training")
}
Write-Host "=== Verify frozen model and cache contracts (no inference) ==="
$check = $arguments.Clone()
$reportIndex = [Array]::IndexOf($check, "--report") + 1
$check[$reportIndex] = Join-Path $Output "preflight.json"
Run-Python ($check + @("--preflight-only"))
if ($PreflightOnly) {
    Write-Host "Frozen preflight passed. Report: $Output"
    exit 0
}
Write-Host "=== Original training validation and candidate ceilings ==="
Run-Python @("scripts/building_native_recovery.py","--dataset",$Dataset,"--work",$Work,
    "--trained",$trained,"--output",(Join-Path $Output "audit"),"--audit-only")
Write-Host "=== Joint frozen comparison using the original trained network ==="
Run-Python $arguments
Write-Host "Reports: $Output"
