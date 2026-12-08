#Requires -Version 5.1
<#
.SYNOPSIS
在 Win11 的 CUDA 环境中顺序运行任务 1 的训练、测试和出图。
.DESCRIPTION
默认运行 28×28 和 32×32 的三个预算、28×28 独立配对及 81×81 无仿射对照。
重跑同一命令会续训已有检查点、补齐缺少的输出，并跳过已完成的阶段。
.EXAMPLE
.\script\run_task1_win11.ps1
.EXAMPLE
.\script\run_task1_win11.ps1 -FromCase course-30k-affine
#>
[CmdletBinding()]
param(
    [string[]]$Case,
    [ValidateRange(0, 2147483647)]
    [int]$Seed = 42,
    [string]$BatchDirectory = 'runs/reproduction/task1-win11',
    [string]$Python = $env:OMNIGLOT_PYTHON,
    [switch]$List,
    [string]$FromCase,
    [switch]$Followup,
    [switch]$Refinement,
    [switch]$Task234Paper81,
    [switch]$Task23Optimization,
    [switch]$Task23Refinement,
    [switch]$Task23Metric,
    [switch]$Task23ViT
)

$ErrorActionPreference = 'Stop'
$useTask234Catalog = $Task234Paper81 -or $Task23Optimization -or $Task23Refinement -or $Task23Metric -or $Task23ViT

function Resolve-Python {
    param([string]$Requested)

    if ($Requested) {
        if (Test-Path -LiteralPath $Requested -PathType Leaf) {
            return (Get-Item -LiteralPath $Requested).FullName
        }
        return (Get-Command -Name $Requested -CommandType Application).Source
    }
    # 这台 Win11 的终端默认激活 Conda base。优先使用已验证的 CUDA 环境。
    $win11Python = 'D:\anaconda_env\omniglot-py311\python.exe'
    if (Test-Path -LiteralPath $win11Python -PathType Leaf) {
        return $win11Python
    }
    if ($env:VIRTUAL_ENV) {
        $candidate = Join-Path $env:VIRTUAL_ENV 'Scripts/python.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    if ($env:CONDA_PREFIX) {
        $candidate = Join-Path $env:CONDA_PREFIX 'python.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    $command = Get-Command python, python3 -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $command) { throw '找不到 Python，请使用 -Python 指定 CUDA 环境的解释器。' }
    return $command.Source
}

function Invoke-ExperimentStage {
    param([string]$Task, [string[]]$StageArguments, [string]$LogPath)

    $log = [IO.StreamWriter]::new($LogPath, $true)
    $log.AutoFlush = $true
    try {
        $log.WriteLine("`n[$(Get-Date -Format s)] $($StageArguments -join ' ')")
        # 5.1 会把普通 stderr 转成错误记录。只在调用 Python 的作用域合并输出，
        # 记录日志的部分仍遇错即停。训练成功与否取决于 Python 的退出码。
        & {
            $ErrorActionPreference = 'Continue'
            & $pythonExe -u -m omniglot_learning $Task @StageArguments 2>&1
        } | ForEach-Object {
            $line = [string]$_
            $log.WriteLine($line)
            Write-Host $line
        }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $log.Dispose()
    }
    if ($exitCode -ne 0) {
        throw "$Task 命令退出码为 $exitCode。检查日志 $LogPath 后可原命令重跑。"
    }
}

function Test-Outputs {
    param([string]$Directory, [string[]]$Names)

    foreach ($name in $Names) {
        $path = Join-Path $Directory $name
        # 阶段标记以点开头。文件带隐藏属性时也要识别已完成的阶段。
        $file = Get-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
        if ($file -isnot [IO.FileInfo] -or $file.Length -eq 0) { return $false }
    }
    return $true
}

function Find-CheckpointRun {
    param([string]$JobDirectory)

    # 只有已提交的 checkpoint.pt 可以续训。首轮前退出留下的空目录保留原日志。
    $checkpointRuns = @(Get-ChildItem -LiteralPath $JobDirectory -Directory -Filter 'run_*' |
        Where-Object { Test-Outputs $_.FullName 'checkpoint.pt' })
    if ($checkpointRuns.Count -gt 1) {
        throw "在 $JobDirectory 找到了多个带检查点的运行目录。使用 -BatchDirectory 指定其他批次目录。"
    }
    if ($checkpointRuns.Count -eq 1) { return $checkpointRuns[0].FullName }
}

function Clear-StageMarker {
    param([string]$RunDirectory, [string]$Name)

    $path = Join-Path $RunDirectory $Name
    if (Test-Path -LiteralPath $path -PathType Leaf) { Remove-Item -LiteralPath $path -Force }
}

function Invoke-ExperimentJob {
    param($Experiment, [string]$SeedDirectory)

    $jobDirectory = Join-Path $SeedDirectory $Experiment.Name
    [void][IO.Directory]::CreateDirectory($jobDirectory)
    if ($useTask234Catalog) {
        $task = $Experiment.Task
        $options = $Experiment.Options + @('--device', 'cuda', '--amp', '--seed', "$Seed")
        $figureStems = $Experiment.FigureStems
    }
    else {
        $task = 'task1'
        if ($Experiment.Config) {
            # 自定义配置已包含配对预算，CLI 不允许再传 --variant。
            $options = @('--config', $Experiment.Config)
        }
        else {
            $options = @('--profile', $Experiment.Profile, '--variant', $Experiment.Variant)
        }
        $options += @('--device', 'cuda', '--amp', '--batched-pairs', '--seed', "$Seed")
        if ($Experiment.Independent) { $options += '--independent-train-pairs' }
        $figureStems = @('training_curves', 'one_shot_episode', 'conv1_filters', 'siamese_architecture')
    }

    # 同一批次的同名组合应使用相同参数，避免混用其他实验的检查点。
    $manifestPath = Join-Path $jobDirectory 'arguments.json'
    $manifest = ConvertTo-Json -InputObject $options -Compress
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        if ((Get-Content -LiteralPath $manifestPath -Raw) -cne $manifest) {
            throw "组合 $($Experiment.Name) 的参数已有记录。使用 -BatchDirectory 指定新的批次目录。"
        }
    }
    else {
        $manifestTemp = "$manifestPath.tmp"
        Set-Content -LiteralPath $manifestTemp -Value $manifest -Encoding utf8 -NoNewline
        Move-Item -LiteralPath $manifestTemp -Destination $manifestPath
    }

    Write-Host "`n[$($Experiment.Name)]"
    $runDirectory = Find-CheckpointRun $jobDirectory
    if (-not $runDirectory -or -not (Test-Outputs $runDirectory @('history.csv', '.trained'))) {
        if ($runDirectory) {
            Clear-StageMarker $runDirectory '.evaluated'
            Clear-StageMarker $runDirectory '.plotted'
            $trainArguments = $options + @('--run-dir', $runDirectory, 'train', '--resume')
        }
        else {
            $runPrefix = Join-Path $jobDirectory 'run'
            $trainArguments = $options + @('--run-prefix', $runPrefix, 'train')
        }
        $trainLog = Join-Path $jobDirectory 'train.log'
        Invoke-ExperimentStage -Task $task -StageArguments $trainArguments -LogPath $trainLog
        $runDirectory = Find-CheckpointRun $jobDirectory
        if (-not $runDirectory -or -not (Test-Outputs $runDirectory 'history.csv')) {
            throw "训练结束后找不到检查点或轮次日志。检查 $trainLog。"
        }
        Set-Content -LiteralPath (Join-Path $runDirectory '.trained') -Value 'ok'
    }

    # 后两阶段显式指定本组训练目录，避免取到同预设下其他批次的最新权重。
    $runOptions = $options + @('--run-dir', $runDirectory)
    $evaluationFiles = @('metrics.json', 'predictions.json')
    if (-not (Test-Outputs $runDirectory ($evaluationFiles + '.evaluated'))) {
        Clear-StageMarker $runDirectory '.plotted'
        $evaluateLog = Join-Path $jobDirectory 'evaluate.log'
        Invoke-ExperimentStage -Task $task -StageArguments ($runOptions + 'evaluate') -LogPath $evaluateLog
        if (-not (Test-Outputs $runDirectory $evaluationFiles)) {
            throw "评估结束后缺少指标或逐题预测。检查 $evaluateLog。"
        }
        Set-Content -LiteralPath (Join-Path $runDirectory '.evaluated') -Value 'ok'
    }

    $figureDirectory = Join-Path $runDirectory 'figures'
    $figureFiles = foreach ($stem in $figureStems) {
        "$stem.svg"
        "$stem.png"
    }
    if (-not (Test-Outputs $runDirectory '.plotted') -or -not (Test-Outputs $figureDirectory $figureFiles)) {
        $figureLog = Join-Path $jobDirectory 'figures.log'
        Invoke-ExperimentStage -Task $task -StageArguments ($runOptions + 'figures') -LogPath $figureLog
        if (-not (Test-Outputs $figureDirectory $figureFiles)) {
            throw "出图结束后缺少图件。检查 $figureLog。"
        }
        Set-Content -LiteralPath (Join-Path $runDirectory '.plotted') -Value 'ok'
    }
    Write-Host "完成 $runDirectory"
}

if ($Followup -and $Refinement) {
    throw '-Followup 和 -Refinement 只能指定其中之一。'
}
$task234Batches = @($Task234Paper81, $Task23Optimization, $Task23Refinement, $Task23Metric, $Task23ViT) | Where-Object { $_ }
if (($useTask234Catalog -and ($Followup -or $Refinement)) -or $task234Batches.Count -gt 1) {
    throw '每次只能指定一个实验批次。'
}
if ($useTask234Catalog) {
    $modulePath = Join-Path $PSScriptRoot 'task234_win11.psm1'
    Import-Module -Name $modulePath -Scope Local -Force
    if ($Task23Optimization) {
        $experiments = @(Get-Task23OptimizationExperiments)
        $defaultBatchDirectory = 'runs/reproduction/task23-optimization-win11'
    }
    elseif ($Task23Refinement) {
        $experiments = @(Get-Task23RefinementExperiments)
        $defaultBatchDirectory = 'runs/reproduction/task23-refinement-win11'
    }
    elseif ($Task23Metric) {
        $experiments = @(Get-Task23MetricExperiments)
        $defaultBatchDirectory = 'runs/reproduction/task23-metric-win11'
    }
    elseif ($Task23ViT) {
        $experiments = @(Get-Task23ViTExperiments)
        $defaultBatchDirectory = 'runs/reproduction/task23-vit-win11'
    }
    else {
        $experiments = @(Get-Task234Paper81Experiments)
        $defaultBatchDirectory = 'runs/reproduction/task234-paper81-win11'
    }
}
elseif ($Followup -or $Refinement) {
    $modulePath = Join-Path $PSScriptRoot 'task1_win11_followup.psm1'
    Import-Module -Name $modulePath -Scope Local
    if ($Refinement) {
        $experiments = @(Get-Task1RefinementExperiments)
        $defaultBatchDirectory = 'runs/reproduction/task1-win11-refinement'
    }
    else {
        $experiments = @(Get-Task1FollowupExperiments)
        $defaultBatchDirectory = 'runs/reproduction/task1-win11-followup'
    }
}
else {
    $experiments = @(foreach ($variant in '150k', '30k-affine', '90k-affine') {
        foreach ($profile in 'course32', 'course') {
            [pscustomobject]@{
                Name = "$profile-$variant"
                Profile = $profile
                Variant = $variant
                Config = $null
                Independent = $false
            }
        }
    })
    $experiments += [pscustomobject]@{
        Name = 'course-150k-independent'
        Profile = 'course'
        Variant = '150k'
        Config = $null
        Independent = $true
    }
    $experiments += [pscustomobject]@{
        Name = 'paper81-150k'
        Profile = 'paper81'
        Variant = '150k'
        Config = $null
        Independent = $false
    }
}

if ($useTask234Catalog -or $Followup -or $Refinement) {
    if (-not $PSBoundParameters.ContainsKey('BatchDirectory')) {
        $BatchDirectory = $defaultBatchDirectory
    }
    if (-not $Case -and -not $FromCase -and -not $List) {
        $experiments = @($experiments | Where-Object { $_.RunByDefault })
    }
}

if ($Case -and $FromCase) {
    throw '-Case 和 -FromCase 只能指定其中之一。'
}
if ($FromCase) {
    # 只保留起点及之后的组合。已有检查点由各组合的恢复流程处理。
    $startIndex = 0
    while ($startIndex -lt $experiments.Count -and $experiments[$startIndex].Name -ne $FromCase) {
        $startIndex += 1
    }
    if ($startIndex -eq $experiments.Count) {
        throw "未知起点 $FromCase。使用 -List 查看组合名。"
    }
    $lastIndex = $experiments.Count - 1
    $experiments = @($experiments[$startIndex..$lastIndex])
}
elseif ($Case) {
    foreach ($name in $Case) {
        if ($name -notin $experiments.Name) { throw "未知组合 $name。使用 -List 查看组合名。" }
    }
    $experiments = $experiments | Where-Object { $_.Name -in $Case }
}
if ($List) {
    if ($useTask234Catalog) {
        $experiments | Format-Table Name, RunByDefault, Task, Protocol
    }
    elseif ($Followup -or $Refinement) {
        $experiments | Format-Table Name, RunByDefault, Profile, Variant
    }
    else {
        $experiments | Format-Table Name, Profile, Variant, Independent
    }
    return
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Resolve-Python $Python
if (-not [IO.Path]::IsPathRooted($BatchDirectory)) {
    $BatchDirectory = Join-Path $projectRoot $BatchDirectory
}
$batchRoot = [IO.Path]::GetFullPath($BatchDirectory)
$seedDirectory = Join-Path $batchRoot "seed-$Seed"
[void][IO.Directory]::CreateDirectory($seedDirectory)

# 只在批跑期间独占此目录。进程退出后系统会释放锁，保留锁文件即可恢复。
$lockPath = Join-Path $seedDirectory '.lock'
$lock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::Write, [IO.FileShare]::None)
$previousEnvironment = @{}
foreach ($name in 'PATH', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONUTF8', 'MPLBACKEND') {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$previousEncoding = [Console]::OutputEncoding
Push-Location -LiteralPath $projectRoot
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    $env:PYTHONHOME = $null
    $env:PYTHONUTF8 = '1'
    $env:MPLBACKEND = 'Agg'
    # 直接调用 Conda 的 python.exe 时，Windows 也需要从该环境找到本机 DLL。
    $pythonRoot = Split-Path -Parent $pythonExe
    foreach ($folder in 'Library/bin', 'Scripts') {
        $directory = Join-Path $pythonRoot $folder
        if (Test-Path -LiteralPath $directory -PathType Container) {
            $env:PATH = $directory + [IO.Path]::PathSeparator + $env:PATH
        }
    }
    Write-Host "Python $pythonExe"
    $cudaCheck = @'
import sys
from importlib.util import find_spec

if find_spec('torch') is None:
    sys.exit(2)

import torch

if not torch.cuda.is_available():
    sys.exit(3)

print(torch.cuda.get_device_name(0))
'@
    & $pythonExe -c $cudaCheck
    switch ($LASTEXITCODE) {
        0 {}
        2 { throw "所选 Python $pythonExe 未安装 PyTorch。使用 -Python 指定已安装 CUDA PyTorch 的环境。" }
        3 { throw "所选 Python $pythonExe 的 PyTorch 无法使用 CUDA。使用 -Python 指定可用的 CUDA 环境。" }
        default { throw "所选 Python $pythonExe 的 CUDA 检查失败。请查看上方错误。" }
    }

    Write-Host "批次目录 $seedDirectory"
    foreach ($experiment in $experiments) {
        Invoke-ExperimentJob -Experiment $experiment -SeedDirectory $seedDirectory
    }
}
finally {
    Pop-Location
    [Console]::OutputEncoding = $previousEncoding
    foreach ($name in $previousEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process')
    }
    $lock.Dispose()
}
