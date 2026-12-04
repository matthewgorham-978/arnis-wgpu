param(
    [ValidateSet("auto", "on", "off")][string]$Mode = "auto",
    [string]$Adapter = ""
)
$ErrorActionPreference = "Stop"
$ArnisRoot = Split-Path -Parent $PSScriptRoot
$ArnisExe = Join-Path $ArnisRoot "target\release\arnis.exe"
if (-not (Test-Path $ArnisExe)) { throw "Build first with .\scripts\Build-ArnisGpu.ps1" }
$ArnisPreviousMode = $env:ARNIS_GPU
$ArnisPreviousAdapter = $env:ARNIS_GPU_ADAPTER
try {
    $env:ARNIS_GPU = $Mode
    if ($Adapter) { $env:ARNIS_GPU_ADAPTER = $Adapter }
    Start-Process -FilePath $ArnisExe -WorkingDirectory $ArnisRoot -Wait
} finally {
    $env:ARNIS_GPU = $ArnisPreviousMode
    $env:ARNIS_GPU_ADAPTER = $ArnisPreviousAdapter
}
