[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("Inventory","Metadata","Smoke","Columbus","Checkpoints","Run","Repeat","Audit")]
    [string]$Action,
    [ValidateSet("Fast","Precision")][string]$Mode="Precision",
    [ValidateSet(1024,2048,4096,8192)][int]$Size=8192,
    [string]$Study="data/building-qualification-20261128-144423",
    [string]$Checkpoint,
    [string]$Previous,
    [switch]$Authorized
)
$ErrorActionPreference="Stop"
Push-Location ((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
try {
    $envName="geofathom"
    switch ($Action) {
        {$_ -in @("Inventory","Metadata","Smoke")} {
            $arguments=@("tooling/building_extraction/building_p3.py",$Action.ToLowerInvariant())
            break
        }
        "Columbus" {
            $arguments=@("tooling/building_extraction/building_columbus.py")
            break
        }
        "Checkpoints" {
            $arguments=@("tooling/building_extraction/building_local.py","checkpoints","--study",$Study)
            break
        }
        "Audit" {
            $arguments=@("tooling/building_extraction/building_local.py","audit","--size","$Size")
            if ($Previous) {$arguments+=@("--previous",$Previous)}
            break
        }
        default {
            if (-not $Authorized) {throw "Model use requires explicit -Authorized."}
            $envName=if ($Mode -eq "Fast") {"geofathom-dino"} else {"geofathom-pix2poly"}
            $arguments=@("tooling/building_extraction/building_local.py",$Action.ToLowerInvariant(),
                         "--mode",$Mode.ToLowerInvariant(),"--size","$Size","--study",$Study,"--authorized")
            if ($Checkpoint) {$arguments+=@("--checkpoint",$Checkpoint)}
            if ($Previous) {$arguments+=@("--previous",$Previous)}
        }
    }
    & conda run --no-capture-output -n $envName python @arguments
    $code=$LASTEXITCODE
    if ($code -ne 0) {throw "Building local workflow failed (exit code $code)."}
} finally {
    Pop-Location
}
