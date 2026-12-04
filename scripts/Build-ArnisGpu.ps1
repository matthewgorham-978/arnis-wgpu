param(
    [switch]$CliOnly,
    [switch]$Benchmark,
    [string]$Adapter = "",
    [ValidateRange(32, 8192)][int]$BenchmarkSize = 1024
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ArnisRoot = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Install Rust with rustup and Visual Studio C++ Build Tools, then reopen PowerShell. See GPU.md."
}
function Invoke-ArnisCargo {
    param([string[]]$CargoArguments)
    & cargo @CargoArguments
    if ($LASTEXITCODE -ne 0) { throw "cargo failed with exit code $LASTEXITCODE" }
}
$ArnisPreviousAdapter = $env:ARNIS_GPU_ADAPTER
$ArnisPreviousSize = $env:ARNIS_GPU_BENCH_SIZE
Push-Location $ArnisRoot
try {
    if ($Adapter) { $env:ARNIS_GPU_ADAPTER = $Adapter }
    $env:ARNIS_GPU_BENCH_SIZE = [string]$BenchmarkSize
    Invoke-ArnisCargo -CargoArguments @("test", "--locked", "-p", "arnis-gpu")
    Invoke-ArnisCargo -CargoArguments @("check", "--locked", "--no-default-features")
    if ($Benchmark) {
        Invoke-ArnisCargo -CargoArguments @("test", "--locked", "--bin", "arnis", "--release", "--no-default-features", "--features", "gpu", "gpu_terrain_matches_cpu", "--", "--ignored", "--nocapture")
        Invoke-ArnisCargo -CargoArguments @("test", "--locked", "--bin", "arnis", "--release", "--no-default-features", "--features", "gpu", "gpu_terrain_benchmark", "--", "--ignored", "--nocapture")
    }
    # Build last: CLI integration tests can also build target/release/arnis.exe.
    $ArnisBuildArguments = @("build", "--locked", "--release", "--features", "gpu")
    if ($CliOnly) { $ArnisBuildArguments += "--no-default-features" }
    Invoke-ArnisCargo -CargoArguments $ArnisBuildArguments
    Write-Host "Built: $(Join-Path $ArnisRoot 'target\release\arnis.exe')"
    Write-Host "Launch with: .\scripts\Run-ArnisGpu.ps1 -Mode auto -Adapter '$Adapter'"
} finally {
    $env:ARNIS_GPU_ADAPTER = $ArnisPreviousAdapter
    $env:ARNIS_GPU_BENCH_SIZE = $ArnisPreviousSize
    Pop-Location
}
