# 各场景的配置、协议和预期图件用于校验三阶段产物。
function New-Task234Case {
    param(
        [string]$Name,
        [string]$Task,
        [string]$Config,
        [string]$Protocol,
        [switch]$BatchValidation,
        [switch]$Optional
    )

    $options = @('--config', "configs/$Task/$Config.toml")
    if ($Protocol) { $options += @('--protocol', $Protocol) }

    $figureStems = @('training_curves')
    switch ($Task) {
        'task2' { $figureStems += 'contrastive_architecture' }
        'task3' { $figureStems += @('triplet_architecture', 'triplet_diagnostics') }
        'task4' {
            $figureStems += 'classifier_architecture'
            if ($Protocol -eq 'closed-set') { $figureStems += 'closed_set_confusions' }
        }
    }
    if ($BatchValidation) { $figureStems += 'batch_validation' }

    [pscustomobject]@{
        Name = $Name
        RunByDefault = -not $Optional
        Task = $Task
        Protocol = $Protocol
        Options = $options
        FigureStems = $figureStems
    }
}

function Get-Task234Paper81Experiments {
    # 先完成图像分类对照，再运行对比损失和三元组的大预算组。
    New-Task234Case -Name 'task4-one-shot' -Task 'task4' -Config 'paper81' -Protocol 'one-shot'
    New-Task234Case -Name 'task4-one-shot-affine' -Task 'task4' -Config 'paper81_affine' -Protocol 'one-shot'
    New-Task234Case -Name 'task4-closed-set' -Task 'task4' -Config 'paper81' -Protocol 'closed-set'
    New-Task234Case -Name 'task4-closed-set-affine' -Task 'task4' -Config 'paper81_affine' -Protocol 'closed-set'
    New-Task234Case -Name 'task2-150k' -Task 'task2' -Config 'paper81'
    New-Task234Case -Name 'task2-150k-affine' -Task 'task2' -Config 'paper81_affine'
    New-Task234Case -Name 'task3-75k-affine' -Task 'task3' -Config 'paper81'
    New-Task234Case -Name 'task3-100k-affine' -Task 'task3' -Config 'paper81_100k_affine' -Optional
}

function Get-Task23OptimizationExperiments {
    # 先测量任务 2 的轮内峰值，再比较权重衰减和三元组预算分配。
    New-Task234Case -Name 'task2-150k-affine-batch-validation' -Task 'task2' -Config 'paper81_affine_batch_validation' -BatchValidation
    New-Task234Case -Name 'task2-150k-affine-wd5e4' -Task 'task2' -Config 'paper81_affine_batch_validation_wd5e4' -BatchValidation
    New-Task234Case -Name 'task3-135k-affine4' -Task 'task3' -Config 'paper81_135k_affine4'
    New-Task234Case -Name 'task3-100k-affine' -Task 'task3' -Config 'paper81_100k_affine' -Optional
}

Export-ModuleMember -Function Get-Task234Paper81Experiments, Get-Task23OptimizationExperiments
