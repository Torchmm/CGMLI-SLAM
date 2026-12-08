﻿param([switch]$Headless)
$ErrorActionPreference = 'Stop'
# Local settings: no arguments required; default opens the SLAM viewer.
$dataset = 'H:/数据集/武汉大学/parking01/converted_mid360_adis16465_flu'
$repoRoot = Split-Path -Parent $PSScriptRoot
# Main executable now includes the calibrated mono/stereo/Hilti reader.
$exe = Join-Path $repoRoot 'CGMLI-SLAM/x64/Release/CGMLI-SLAM.exe'
$configuration = Join-Path $PSScriptRoot 'wuhan_parking01_estimator.yaml'
$output = Join-Path $repoRoot ('results/wuhan_parking01_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$dependencies = @(
 'H:/BaiduSyncdisk/visualization/slam_windows/build-bundled/install-check/bin',
 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin',
 'H:/BaiduSyncdisk/vs2022/opencv4.8.0/x64/vc17/bin',
 'H:/BaiduSyncdisk/vs2022/glog0.3.5/bin',
 'H:/BaiduSyncdisk/vs2022/gflags2.2.0/Lib',
 'H:/BaiduSyncdisk/vs2022/gflags2.2.0/bin',
 'H:/BaiduSyncdisk/vs2022/ceres-solver2.2.0/bin',
 'H:/BaiduSyncdisk/vs2022/suitesparse_7.5.1.1/bin',
 'H:/BaiduSyncdisk/vs2022/tbb/2023.0/bin',
 'H:/BaiduSyncdisk/vs2022/PCL_1.15/PCL 1.15.0/bin',
 'H:/BaiduSyncdisk/vs2022/PCL_1.15/PCL 1.15.0/3rdParty/FLANN/bin',
 'H:/BaiduSyncdisk/vs2022/PCL_1.15/PCL 1.15.0/3rdParty/VTK/bin'
)
foreach ($path in @($exe, $configuration, (Join-Path $dataset 'summary.json'))) {
 if (!(Test-Path -LiteralPath $path)) { throw "Missing required input: $path" }
}
$receipt = Get-Content -LiteralPath (Join-Path $dataset 'summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (!$receipt.complete) { throw 'Dataset conversion is incomplete.' }
$previousPath = $env:PATH
try {
 $available = $dependencies | Where-Object { Test-Path -LiteralPath $_ }
 $env:PATH = ($available -join ';') + ';' + $previousPath
 $runArguments = @($configuration, $dataset, $output)
 if ($Headless) { $runArguments = @('--headless') + $runArguments }
 Write-Host "Configuration: $configuration"
 Write-Host "Output: $output"
 & $exe @runArguments
 $result = $LASTEXITCODE
 if ($result -ne 0) { throw "SLAM exited with code $result. Inspect its [Init][IMU] and [LiDAR][Bootstrap] logs." }
} finally { $env:PATH = $previousPath }
