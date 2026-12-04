#Requires -Version 5.1
<#
.SYNOPSIS
运行任务 1 的逐层 L2 与配对预算对照。
.DESCRIPTION
默认顺序执行 32×32 特征层 L2 对照及 28×28 的 150k 仿射组。
每组完成训练、评估和出图。重跑会从已有检查点恢复，跳过已完成阶段。
.EXAMPLE
.\script\run_task1_followup_win11.ps1
.EXAMPLE
.\script\run_task1_followup_win11.ps1 -Case paper81-30k-affine
#>
[CmdletBinding()]
param(
    [string[]]$Case,
    [ValidateRange(0, 2147483647)]
    [int]$Seed = 42,
    [string]$BatchDirectory,
    [string]$Python,
    [switch]$List
)

# 复用首批脚本的 CUDA 检查、批次锁和三个阶段的恢复逻辑。
$runner = Join-Path $PSScriptRoot 'run_task1_win11.ps1'
& $runner @PSBoundParameters -Followup
