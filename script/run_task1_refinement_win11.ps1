#Requires -Version 5.1
<#
.SYNOPSIS
运行任务 1 的高配对预算、仿射顺序和特征层学习率对照。
.DESCRIPTION
前三组沿用 28×28 或 32×32 课程骨干，每组使用 150k 基础对与八份仿射副本。
81×81 有效卷积增强组可通过 -Case 单独选择。
每组依次训练、正式评估和出图。中断后重跑原命令会续训并补齐未完成的阶段。
.EXAMPLE
.\script\run_task1_refinement_win11.ps1
.EXAMPLE
.\script\run_task1_refinement_win11.ps1 -Case paper81-150k-affine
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

# 复用检查点续训、批次锁和三个阶段的执行逻辑。
$runner = Join-Path $PSScriptRoot 'run_task1_win11.ps1'
& $runner @PSBoundParameters -Refinement
