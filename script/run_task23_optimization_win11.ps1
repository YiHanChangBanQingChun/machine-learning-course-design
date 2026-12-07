#Requires -Version 5.1
<#
.SYNOPSIS
运行任务 2、3 的 81×81 验证优化对照，统一使用 seed 42。
.DESCRIPTION
各组依次训练、评估和出图。重跑原命令可从最近完整轮次续训。
.EXAMPLE
.\script\run_task23_optimization_win11.ps1 -List
#>
[CmdletBinding()]
param(
    [string[]]$Case,
    [string]$BatchDirectory,
    [string]$Python,
    [switch]$List
)

$runner = Join-Path $PSScriptRoot 'run_task1_win11.ps1'
& $runner @PSBoundParameters -Task23Optimization
