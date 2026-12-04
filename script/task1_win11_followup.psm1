#Requires -Version 5.1

function Get-Task1FollowupExperiments {
    # 第一组对照已有的 32×32、90k 仿射基线，只修改特征层的正则系数。
    [pscustomobject]@{
        Name = 'course32-90k-affine-feature-l2'
        Profile = $null
        Variant = $null
        Config = 'configs/task1/experiments/course32_90k_affine_feature_l2.toml'
        Independent = $false
        RunByDefault = $true
    }
    # 第二组沿用 28×28 骨干和增强，仅扩大基础对数。
    [pscustomobject]@{
        Name = 'course-150k-affine'
        Profile = 'course'
        Variant = '150k-affine'
        Config = $null
        Independent = $false
        RunByDefault = $true
    }
    # 这组与已有的 28×28、32×32 同预算增强组比较。轮时接近预算，单独选择。
    [pscustomobject]@{
        Name = 'paper81-30k-affine'
        Profile = 'paper81'
        Variant = '30k-affine'
        Config = $null
        Independent = $false
        RunByDefault = $false
    }
}

Export-ModuleMember -Function Get-Task1FollowupExperiments
