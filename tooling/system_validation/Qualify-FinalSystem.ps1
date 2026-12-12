[CmdletBinding()]
param(
    [ValidateSet('Retry','Full')][string]$Mode='Full',
    [string]$ScratchRoot=''
)

$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location -LiteralPath $root
$python=(Resolve-Path '.venv\Scripts\python.exe').Path

# Keep durable evidence in the repository but pytest work files close to
# the volume root. Windows legacy APIs count the terminating NUL in MAX_PATH.
# Preserve production UUIDs, SHA-256 directory names and artifact names.
if (!$ScratchRoot) {
    $ScratchRoot=Join-Path ([IO.Path]::GetPathRoot($root)) 'gfq'
}
$ScratchRoot=[IO.Path]::GetFullPath($ScratchRoot)
if ($ScratchRoot.Length -gt 24) {
    throw 'Choose a short dedicated scratch directory, such as E:\gfq.'
}
New-Item -ItemType Directory -Path $ScratchRoot -Force | Out-Null
$nonce=[Guid]::NewGuid().ToString('N').Substring(0,8)
$scratch=Join-Path $ScratchRoot $nonce
if (Test-Path -LiteralPath $scratch) {
    throw 'Scratch directory already exists; refusing to reuse it.'
}
# pytest owns this previously nonexistent path. Never point --basetemp at
# an existing workspace, evidence folder, or project data.
$stamp=(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+$nonce
$output=Join-Path $root ('build\final-unified-qualification-'+$Mode.ToLowerInvariant()+'-'+$stamp)
New-Item -ItemType Directory -Path $output | Out-Null
Write-Host "Evidence directory: $output"
Write-Host "Isolated pytest scratch: $scratch"

$env:GEOFATHOM_NATIVE_LIBRARY=(Resolve-Path 'build\native-cartography-cuda\Release\geofathom_native.dll').Path
$env:GEOFATHOM_REQUIRE_NATIVE='1'
$env:GEOFATHOM_LOCAL_RASTER_IMPORT='1'
$env:MPLBACKEND='Agg'
Remove-Item Env:\GEOFATHOM_VISION_DEVICE -ErrorAction SilentlyContinue
Remove-Item Env:\GEOFATHOM_VISION_STRICT_CUDA -ErrorAction SilentlyContinue

if ($Mode -eq 'Full') {
    $env:GEOFATHOM_8192_RECONSTRUCTION='1'
    $env:GEOFATHOM_STRESS_8K='1'
    $env:GEOFATHOM_STRESS_16K='1'
    $env:GEOFATHOM_STRESS_MILLION_SEGMENTS='1'
    $env:GEOFATHOM_REQUIRE_REMOTE_GDAL='1'
    $env:GEOFATHOM_REQUIRE_SPATIAL_GDAL='1'
    $env:GEOFATHOM_GPU_ACCEPTANCE_MODEL='hotosm-dinov3s-buildings-fp32'
    if (!$env:GEOFATHOM_TEST_POSTGIS_DSN) {
        throw 'The isolated PostGIS test service must be configured.'
    }
    Get-Command gdalwarp,gdal_viewshed -ErrorAction Stop | Out-Null
    & $python -c "import os, psycopg, pysheds, onnxruntime as ort; from numba import cuda; assert cuda.is_available(); assert 'CUDAExecutionProvider' in ort.get_available_providers(); c=psycopg.connect(os.environ['GEOFATHOM_TEST_POSTGIS_DSN'],connect_timeout=5); assert c.execute('SELECT postgis_version()').fetchone()[0]; c.close()"
    if ($LASTEXITCODE -ne 0) { throw 'Full qualification environment is incomplete.' }
    $targets=@('tests')
    $expected=3722
} else {
    $targets=@(
        'tests/geospatial_vision/test_building_upgrade.py::test_plan_workers_second_pass_evaluation_and_cached_repeat',
        'tests/storage/test_exchange.py::test_batch_failure_is_atomic_and_skip_has_downloadable_report',
        'tests/storage/test_exchange.py::test_export_scope_project_ownership_extent_layer_and_fields',
        'tests/storage/test_exchange.py::test_real_running_import_can_be_cancelled_inside_sql_transaction',
        'tests/storage/test_exchange.py::test_import_receipt_and_features_commit_together_even_if_worker_exits_after_commit'
    )
    $expected=5
}

git rev-parse HEAD | Set-Content (Join-Path $output 'commit.txt')
if ($LASTEXITCODE -ne 0) { throw 'Unable to record tested commit.' }
git status --porcelain | Set-Content (Join-Path $output 'working-tree.txt')
if ($LASTEXITCODE -ne 0) { throw 'Unable to record working tree state.' }
& $python -m pip list --format=freeze | Set-Content (Join-Path $output 'dependencies.txt')
if ($LASTEXITCODE -ne 0) { throw 'Unable to record dependencies.' }
$scratch | Set-Content (Join-Path $output 'scratch-path.txt')

$xmlPath=Join-Path $output 'results.xml'
$logPath=Join-Path $output 'qualification.log'
$arguments=@('-m','pytest','-q','-rs')+$targets+@("--basetemp=$scratch","--junitxml=$xmlPath")
& $python @arguments | Tee-Object -FilePath $logPath
$code=$LASTEXITCODE
if (!(Test-Path -LiteralPath $xmlPath)) {
    throw "No JUnit evidence generated (pytest exit code $code)."
}
[xml]$report=Get-Content -LiteralPath $xmlPath -Raw
$total=@($report.SelectNodes('//testcase')).Count
$unpassed=@($report.SelectNodes('//testcase[skipped or failure or error]')).Count
$passed=$total-$unpassed
$qualified=($code -eq 0 -and $total -eq $expected -and $unpassed -eq 0)
[ordered]@{
    mode=$Mode; expected=$expected; total=$total; passed=$passed
    unpassed=$unpassed; pytest_exit_code=$code; qualified=$qualified
} | ConvertTo-Json | Set-Content (Join-Path $output 'qualification-status.json')
if (!$qualified) {
    throw "QUALIFICATION FAILED: $passed/$total passed; expected $expected; unpassed $unpassed; pytest exit $code. Evidence: $output"
}
if ($Mode -eq 'Retry') {
    Write-Host "FAILED TEST RETRY: $passed/$total PASS" -ForegroundColor Green
} else {
    Write-Host "FINAL UNIFIED QUALIFICATION: $passed/$total PASS" -ForegroundColor Green
}
Write-Host "Evidence directory: $output"
exit 0
