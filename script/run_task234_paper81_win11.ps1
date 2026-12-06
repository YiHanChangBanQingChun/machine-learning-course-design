#Requires -Version 5.1
<#
.SYNOPSIS
在 Windows PowerShell 5.1 中运行任务 2–4 的 81×81 对照，统一使用 seed 42。
.DESCRIPTION
各组依次训练、评估和出图。重跑原命令可续训并补齐缺少的阶段。
.EXAMPLE
.\script\run_task234_paper81_win11.ps1 -List
.EXAMPLE
.\script\run_task234_paper81_win11.ps1
.EXAMPLE
.\script\run_task234_paper81_win11.ps1 -Case task3-100k-affine
#>
[CmdletBinding()]
param(
    [string[]]$Case,
    [string]$BatchDirectory,
    [string]$Python,
    [switch]$List
)

# 复用原 Win11 脚本的 CUDA 环境定位、批次锁和三阶段恢复流程。
$runner = Join-Path $PSScriptRoot 'run_task1_win11.ps1'
& $runner @PSBoundParameters -Task234Paper81
