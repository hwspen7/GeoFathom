[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Work,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Study = "data/building-qualification-20261128-144423",
    [switch]$SAM3,
    [switch]$LearnedRaw,
    [string]$Learner = "data/building-proposal-learning/trained",
    [switch]$Authorized
)
$ErrorActionPreference = "Stop"
Push-Location ((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
try {
    if ($LearnedRaw -and !$SAM3) { throw "-LearnedRaw requires -SAM3." }
    $arguments = @("tooling/building_extraction/building_final.py","--source",$Source,"--work",$Work,
        "--output",$Output,"--study",$Study)
    if ($SAM3) { $arguments += "--sam3" }
    if ($LearnedRaw) { $arguments += @("--learned",$Learner) }
    if ($Authorized) { $arguments += "--authorized" }
    & conda run --no-capture-output -n geofathom-dino python -u @arguments
    if ($LASTEXITCODE -ne 0) { throw "Building inference failed; no existing checkpoint or output overwritten." }
} finally { Pop-Location }
