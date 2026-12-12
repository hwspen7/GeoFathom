[CmdletBinding()]
param(
    [string]$Dataset = "data/building-training-expanded/dataset.json",
    [string]$Baseline = "data/building-urban48-upgrade/four-model-studies/71bed99f234188b8afa2a758e846a1993d6a3a1294ebc740ebf1bde9d94425f9/report.json",
    [string]$Work = "data/building-proposal-learning",
    [ValidateRange(1,100)][int]$Epochs = 12,
    [ValidateSet("sam3","hisup","polyworld")][string[]]$Models = @("sam3","hisup","polyworld"),
    [switch]$DetailGrid
)
$ErrorActionPreference = "Stop"
Set-Location ((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))

function Run-Python {
    param([string]$Environment, [string[]]$Arguments)
    & conda run --no-capture-output -n $Environment python -u @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Failed ($Environment): $($Arguments -join ' ')"
    }
}

if (($Models | Select-Object -Unique).Count -ne $Models.Count) {
    throw "Duplicate model"
}
$old = Get-Content $Baseline -Raw | ConvertFrom-Json
$plan = "data/building-urban48-upgrade/plans/$($old.parent_plan).json"
$catalog = @{
    sam3 = @{Environment="geofathom-sam3"; Upstream="data/upstream/sam3"; Weight="data/weights/sam3/sam3.pt"; Extra=@(); Scales=@("0.5","1.0","2.0")}
    hisup = @{Environment="geofathom-hisup"; Upstream="data/upstream/HiSup"; Weight="data/weights/hisup/crowdai_hrnet48_e100.pth"; Extra=@(); Scales=@("1.0")}
    polyworld = @{Environment="geofathom-sam3"; Upstream="data/upstream/PolyWorld"; Weight="data/weights/polyworld/polyworld_backbone"; Extra=@("--auxiliary","seg-head=data/weights/polyworld/polyworld_seg_head","matching=data/weights/polyworld/polyworld_matching"); Scales=@("1.0")}
}
$eval = Join-Path $Work "evaluation"
$trained = Join-Path $Work "trained"
$captures = @()
foreach ($model in $Models) {
    $cfg = $catalog[$model]
    $revision = (& git -C $cfg.Upstream rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or !$revision) { throw "Cannot identify source for $model" }
    $digest = (Get-FileHash $cfg.Weight -Algorithm SHA256).Hash.ToLower()
    $common = @("--model",$model,"--upstream",$cfg.Upstream,"--upstream-revision",$revision,
        "--checkpoint",$cfg.Weight,"--checkpoint-sha256",$digest,"--device","cuda","--authorized")
    $grid = @()
    $scales = $cfg.Scales
    if ($model -eq "sam3" -and $DetailGrid) {
        $grid = @("--tile-size","256","--stride","192")
        $scales = @("0.5","1.0")
    }
    $capture = Join-Path $Work "training-$model"
    $captures += $capture
    Write-Host "=== Capture training proposals: $model ==="
    Run-Python $cfg.Environment (@("tooling/building_extraction/building_proposal_learning.py","capture","--dataset",$Dataset,"--output",$capture) + $common + $grid + @("--scales") + $scales + $cfg.Extra)
    Write-Host "=== Frozen evaluation: $model ==="
    if (!(Test-Path (Join-Path $eval "$model/inputs.json"))) {
        Run-Python "geofathom-dino" (@("tooling/building_extraction/building_expert_study.py","prepare","--workspace",$eval,"--plan",$plan,"--suite","--model",$model) + $grid)
    }
    Run-Python $cfg.Environment (@("tooling/building_extraction/building_expert_study.py","capture","--workspace",$eval) + $common + @("--scales") + $scales + $cfg.Extra)
}
Write-Host "=== Train quality and geometry ==="
if (!(Test-Path (Join-Path $trained "report.json"))) {
    if (Test-Path $trained) {
        throw "Incomplete training directory; preserve it and move it aside before starting a fresh training run."
    }
    Run-Python "geofathom-dino" (@("tooling/building_extraction/building_proposal_learning.py","train","--dataset",$Dataset,"--output",$trained,
        "--epochs","$Epochs","--device","cuda","--authorized","--captures") + $captures)
}
Write-Host "=== Score learned correction against frozen historical baseline ==="
Run-Python "geofathom-dino" (@("tooling/building_extraction/building_expert_study.py","score","--workspace",$eval,"--plan",$plan,
    "--baseline-report",$Baseline,"--suite","--proposal-checkpoint",$trained,"--models") + $Models)
