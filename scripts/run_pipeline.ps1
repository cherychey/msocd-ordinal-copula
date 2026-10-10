<#
.SYNOPSIS
    Run the whole experiment pipeline sequentially on Windows.

.DESCRIPTION
    Each stage gets the machine to itself.  Running the stages concurrently is
    possible but strongly discouraged: the O(n^2) clustering back-ends allocate
    hundreds of megabytes and the drivers slow each other down by more than an
    order of magnitude.

.EXAMPLE
    .\scripts\run_pipeline.ps1
    .\scripts\run_pipeline.ps1 -NMain 4000 -SkipFullscale
#>
[CmdletBinding()]
param(
    [int]$NMain = 4000,
    [int]$TheoryN = 3000,
    [int]$Reps = 200,
    [int]$RepsSmall = 60,
    [int]$NPairs = 20,
    [switch]$SkipFullscale,
    [switch]$SkipSimulation
)

$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$logs = Join-Path $repoRoot "results\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$env:PYTHONPATH = Join-Path $repoRoot "src"
$env:OMP_NUM_THREADS = "6"
$env:OPENBLAS_NUM_THREADS = "6"
$env:MKL_NUM_THREADS = "6"
$PSNativeCommandUseErrorActionPreference = $false

$script:results = @()

function Invoke-Stage {
    param([string]$Label, [string]$LogFile, [string[]]$StageArgs)
    $log = Join-Path $logs $LogFile
    Write-Host ("=== {0}  ->  {1}" -f $Label, $LogFile) -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $py -u @StageArgs *> $log
    $code = $LASTEXITCODE
    $sw.Stop()
    $mins = [math]::Round($sw.Elapsed.TotalSeconds / 60, 1)
    $status = if ($code -eq 0) { "ok" } else { "FAILED($code)" }
    Write-Host ("    {0} in {1} min" -f $status, $mins) -ForegroundColor $(if ($code -eq 0) { "Green" } else { "Red" })
    Get-Content $log -Tail 3 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    | $_" }
    $script:results += [pscustomobject]@{ Stage = $Label; Status = $status; Minutes = $mins }
}

$exp = Join-Path $repoRoot "experiments"

Invoke-Stage "theory" "theory.log" @(
    "$exp\run_theory.py", "--n", "$TheoryN", "--n-latent", "300")

if (-not $SkipSimulation) {
    Invoke-Stage "simulation" "simulation.log" @(
        "$exp\run_simulation.py", "--reps", "$Reps", "--reps-small", "$RepsSmall")
}

foreach ($ds in @("mnist", "cifar10")) {
    Invoke-Stage "$ds-main" "grid_${ds}_main.log" @(
        "$exp\run_grid.py", "--dataset", $ds, "--n", "$NMain", "--table", "main",
        "--log-every", "7")
    Invoke-Stage "$ds-ablation" "grid_${ds}_ablation.log" @(
        "$exp\run_grid.py", "--dataset", $ds, "--n", "$NMain", "--table", "ablation",
        "--log-every", "3")
    Invoke-Stage "$ds-stability" "stability_$ds.log" @(
        "$exp\run_stability.py", "--dataset", $ds, "--n", "$NMain",
        "--n-pairs", "$NPairs",
        "--descriptors", "msocd", "raw", "rank", "hist64", "lbp", "hog")
}

if (-not $SkipFullscale) {
    Invoke-Stage "fullscale-mnist" "fullscale_mnist.log" @(
        "$exp\run_fullscale.py", "--dataset", "mnist",
        "--descriptors", "msocd", "raw", "rank", "lbp",
        "--conditions", "identity", "gamma_0.45", "per_image_gamma", "hist_equalisation")
    Invoke-Stage "fullscale-cifar10" "fullscale_cifar10.log" @(
        "$exp\run_fullscale.py", "--dataset", "cifar10",
        "--descriptors", "msocd", "raw", "rank", "lbp",
        "--conditions", "identity", "gamma_0.45", "per_image_gamma", "hist_equalisation",
        "--no-confirm")
}

Write-Host "`n=== pipeline summary ===" -ForegroundColor Cyan
$script:results | Format-Table -AutoSize
$failed = @($script:results | Where-Object { $_.Status -ne "ok" })
if ($failed.Count) {
    Write-Host ("{0} stage(s) failed" -f $failed.Count) -ForegroundColor Red
    exit 1
}
Write-Host "all stages ok. Next: python scripts/make_figures.py; python scripts/make_macros.py" -ForegroundColor Green
