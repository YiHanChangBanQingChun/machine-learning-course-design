#Requires -Version 5.1
<#
.SYNOPSIS
运行任务 2、3 的度量学习精修对照：半困难挖掘、嵌入容量与间隔，统一使用 seed 42。
.DESCRIPTION
保持 CNN＋对比/三元组损失与最近邻测试不变，只改采样、嵌入宽度和间隔。
各组依次训练、评估和出图。重跑原命令可从最近完整轮次续训，已完成的阶段自动跳过。
.EXAMPLE
.\script\run_task23_metric_win11.ps1 -List
#>
[CmdletBinding()]
param(
    [string[]]$Case,
    [string]$BatchDirectory,
    [string]$Python,
    [switch]$List
)

$runner = Join-Path $PSScriptRoot 'run_task1_win11.ps1'
& $runner @PSBoundParameters -Task23Metric
