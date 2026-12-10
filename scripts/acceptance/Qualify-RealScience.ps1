[CmdletBinding()]
param([string]$Archive='', [string]$Manifest='', [string[]]$PublicGroups=@(),
      [switch]$UseRunningApi, [switch]$SkipRegression, [switch]$PromptDataTokens,
      [switch]$PromptAsfCredentials, [string]$OperaDirectory='', [switch]$QualifyAllFigures)
$ErrorActionPreference='Stop'
if ($PromptDataTokens) {
    foreach ($name in @('NEON_API_TOKEN','EARTHDATA_TOKEN')) {
        if (![Environment]::GetEnvironmentVariable($name,'Process')) {
            $secure=Read-Host "Enter $name (leave blank to skip)" -AsSecureString
            $ptr=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
            try {
                $value=[Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
                if ($value) { [Environment]::SetEnvironmentVariable($name,$value,'Process') }
            } finally {
                [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
                Remove-Variable value -ErrorAction SilentlyContinue
            }
        }
    }
}
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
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
    if ($UseRunningApi) { throw 'Existing API requires its original administrator token.' }
    $env:GEOFATHOM_MODEL_ADMIN_TOKEN=[Guid]::NewGuid().ToString('N')+[Guid]::NewGuid().ToString('N')
}
if (!$Archive) {
    $study=Get-ChildItem build -Directory -Filter 'xiamen-island-full-*' |
        Where-Object { Test-Path (Join-Path $_.FullName 'research.zip') } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$study) { throw 'Verified Xiamen source archive not found.' }
    $Archive=Join-Path $study.FullName 'research.zip'
}
$Archive=(Resolve-Path -LiteralPath $Archive).Path
if ($Manifest) { $Manifest=(Resolve-Path -LiteralPath $Manifest).Path }
& $python -m pip install -c requirements/locks/windows.lock 'h5py>=3.11,<4' 'laspy[lazrs]>=2.5,<3'
if ($LASTEXITCODE -ne 0) { throw 'Public science dependency installation failed.' }
if ($PromptAsfCredentials) {
    & $python -m pip install -c requirements/locks/windows.lock 'asf-search>=10.0.5,<12'
    if ($LASTEXITCODE -ne 0) { throw 'Official ASF client installation failed.' }
    $env:GEOFATHOM_ASF_INTERACTIVE='1'
} else {
    Remove-Item Env:GEOFATHOM_ASF_INTERACTIVE -ErrorAction SilentlyContinue
}
if ($OperaDirectory) {
    $env:GEOFATHOM_OPERA_DIRECTORY=(Resolve-Path -LiteralPath $OperaDirectory).Path
} else {
    Remove-Item Env:GEOFATHOM_OPERA_DIRECTORY -ErrorAction SilentlyContinue
}
if (!$SkipRegression) {
    & $python -m pytest -q tests/research/test_research_public_sources.py tests/research/test_research_real_protocols.py tests/research/test_research_professional_policy.py tests/visualization/test_research_figure_library.py tests/research/test_research_campaign_inputs.py tests/api/test_real_tool_coverage.py tests/geometry/test_spectral_complex_regions.py tests/vision/test_tiled_raster.py tests/research/test_research_agent.py
    if ($LASTEXITCODE -ne 0) { throw 'Scientific regression failed.' }
}
& $python -m scripts.research_real_campaign --source-catalog
if ($LASTEXITCODE -ne 0) { throw 'Public source registry validation failed.' }
if (!$UseRunningApi) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\scripts\launchers\Local-Research.ps1' -Mode Start
    if ($LASTEXITCODE -ne 0) { throw 'GeoFathom startup failed.' }
}
$out="build\real-scientific-campaign-$(Get-Date -Format yyyyMMdd-HHmmss)"
$campaign=@('-u','-m','scripts.research_real_campaign','--archive',$Archive,'--output',$out,'--public-sources','--execute')
if ($Manifest) { $campaign+=@('--manifest',$Manifest) }
if ($PublicGroups.Count) { $campaign+=@('--public-groups')+$PublicGroups }
& $python @campaign
$code=$LASTEXITCODE
if ($code -notin @(0,2)) { throw "Scientific campaign failed with exit code $code." }
$result=Get-Content (Join-Path $out 'coverage.json') -Raw | ConvertFrom-Json
$result.coverage | Select-Object tool,status | Format-Table -AutoSize
Write-Host "Verified: $($result.verified_tools)/$($result.registered_tools)"
$result.status_counts | Format-List
Write-Host '===== PROFESSIONAL PUBLICATION INVENTORY ====='
$quality = @(Get-ChildItem $out -Recurse -File -Filter 'publication-quality.json' |
    ForEach-Object { Get-Content $_.FullName -Raw | ConvertFrom-Json })
$inventory = [ordered]@{ publications = $quality.Count; rendered = 0; thematic_map = 0; spatial_composite = 0; scientific_statistic = 0 }
foreach ($q in $quality) {
    if (!$q.figure_inventory) { throw 'Publication figure inventory missing.' }
    foreach ($key in @('rendered','thematic_map','spatial_composite','scientific_statistic')) {
        $inventory[$key] += [int]$q.figure_inventory.$key
    }
}
if ($inventory.rendered -ne ($inventory.thematic_map + $inventory.spatial_composite + $inventory.scientific_statistic)) {
    throw 'Professional figure inventory totals differ.'
}
$inventory | ConvertTo-Json | Set-Content (Join-Path $out 'professional-figure-inventory.json') -Encoding utf8
$inventory | Format-Table -AutoSize
Write-Host '===== REMAINING TOOL EVIDENCE ====='
$result.remaining | ConvertTo-Json -Depth 30
if ($QualifyAllFigures) {
    & $python -u -m scripts.qualify_real_figure_library --campaign $out --output (Join-Path $out 'complete-figure-qualification')
    $figureCode=$LASTEXITCODE
    if ($figureCode -notin @(0,2)) { throw "Full figure qualification failed with exit code $figureCode." }
    if ($figureCode -ne 0) { $code=2 }
}
Write-Host "Evidence directory: $out"
exit $code
