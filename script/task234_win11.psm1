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

function Get-Task23RefinementExperiments {
    # 先验证任务 2 的逐轮重采样能否缓解首轮后过拟合，再用轮内验证收紧任务 3 的选模。
    New-Task234Case -Name 'task2-150k-affine-epoch-random' -Task 'task2' -Config 'paper81_affine_epoch_random' -BatchValidation
    New-Task234Case -Name 'task3-75k-affine-batch-validation' -Task 'task3' -Config 'paper81_batch_validation' -BatchValidation
    New-Task234Case -Name 'task2-150k-affine-epoch-random-wd5e4' -Task 'task2' -Config 'paper81_affine_epoch_random_wd5e4' -BatchValidation
    New-Task234Case -Name 'task3-100k-affine-batch-validation' -Task 'task3' -Config 'paper81_100k_batch_validation' -BatchValidation -Optional
    New-Task234Case -Name 'task3-margin075-batch-validation' -Task 'task3' -Config 'paper81_margin075_batch_validation' -BatchValidation -Optional
    # 沿用旧批次已准备好的同预算样本构成对照，供替换旧队列时选用。
    New-Task234Case -Name 'task3-135k-affine4' -Task 'task3' -Config 'paper81_135k_affine4' -Optional
}

function Get-Task23MetricExperiments {
    # 显式点名才运行这两个配对规则对照，保留旧批次默认清单。
    New-Task234Case -Name 'task2-matched-control' -Task 'task2' -Config 'paper81_affine_matched_control' -BatchValidation -Optional
    New-Task234Case -Name 'task2-matched-active' -Task 'task2' -Config 'paper81_affine_matched_active' -BatchValidation -Optional
    # 复用已完成的 0.01 随机配对对照，只补跑减半学习率。
    New-Task234Case -Name 'task2-matched-control-lr005' -Task 'task2' -Config 'paper81_affine_matched_control_lr005' -BatchValidation -Optional
    # 保持 CNN＋对比/三元组损失，只改嵌入容量、间隔与困难负例挖掘。
    New-Task234Case -Name 'task2-150k-affine-semi-hard' -Task 'task2' -Config 'paper81_affine_semi_hard' -BatchValidation
    New-Task234Case -Name 'task2-150k-affine-semi-hard-window' -Task 'task2' -Config 'paper81_affine_semi_hard_window' -BatchValidation
    New-Task234Case -Name 'task2-150k-affine-embed512' -Task 'task2' -Config 'paper81_affine_embed512' -BatchValidation
    New-Task234Case -Name 'task2-150k-affine-margin12' -Task 'task2' -Config 'paper81_affine_margin12' -BatchValidation
    New-Task234Case -Name 'task2-150k-affine-embed4096' -Task 'task2' -Config 'paper81_affine_embed4096' -BatchValidation -Optional
    New-Task234Case -Name 'task3-75k-affine-mining-window' -Task 'task3' -Config 'paper81_mining_window' -BatchValidation
}

function Get-Task23ViTExperiments {
    # 先用 28×28 ViT 筛选对比学习是否可行，再跑 81×81 主组；任务 3 的 ViT 组可选。
    New-Task234Case -Name 'task2-vit28-affine' -Task 'task2' -Config 'vit28_affine' -BatchValidation
    New-Task234Case -Name 'task2-vit81-affine' -Task 'task2' -Config 'vit81_affine' -BatchValidation
    New-Task234Case -Name 'task3-vit81-affine' -Task 'task3' -Config 'vit81_affine' -BatchValidation -Optional
}

Export-ModuleMember -Function Get-Task234Paper81Experiments, Get-Task23OptimizationExperiments, Get-Task23RefinementExperiments, Get-Task23MetricExperiments, Get-Task23ViTExperiments
