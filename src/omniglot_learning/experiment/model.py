"""Shared multi-scale spatial encoder for Omniglot character matching."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_norm(in_channels: int, out_channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    """构建保留空间对齐的卷积和批归一化。
    Args:
        in_channels (int): 输入通道数。
        out_channels (int): 输出通道数。
        kernel (int): 卷积核大小。
        stride (int): 卷积步长。
    Returns:
        nn.Sequential: 卷积和批归一化的组合。
    """
    padding = kernel // 2
    block = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, padding, bias=False),
        nn.BatchNorm2d(out_channels),
    )
    return block


class ResidualBlock(nn.Module):
    """两层卷积的残差块，尺寸变化时投影捷径分支。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        """在第一层卷积和捷径上使用相同的下采样步长。
        Args:
            in_channels (int): 输入通道数。
            out_channels (int): 输出通道数。
            stride (int): 第一层卷积的步长。
        """
        super().__init__()
        self.conv1 = conv_norm(in_channels, out_channels, 3, stride)
        self.conv2 = conv_norm(out_channels, out_channels, 3)
        if in_channels == out_channels and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = conv_norm(in_channels, out_channels, 1, stride)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """计算卷积分支与捷径之和，再施加 ReLU。
        Args:
            images (torch.Tensor): [batch, channel, height, width] 图像。
        Returns:
            torch.Tensor: [batch, channel, height, width] 输出特征。
        """
        features = self.conv1(images)
        activations = F.relu(features)
        residual = self.conv2(activations)
        shortcut = self.skip(images)
        updated = F.relu(residual + shortcut)
        return updated


class SpatialEncoder(nn.Module):
    """融合精细和粗略的空间特征，然后学习全局与局部嵌入。"""

    def __init__(
        self,
        classes: int,
        width: int = 32,
        local_weight: float = 0.0,
        image_size: int = 40,
        learned_relation: bool = False,
    ) -> None:
        """建立多尺度卷积、全局向量及可选的局部匹配分支。"""
        super().__init__()
        self.stem = nn.Sequential(conv_norm(1, width, 5, 2), nn.ReLU())
        self.fine = ResidualBlock(width, width, 1)
        self.middle = ResidualBlock(width, width * 2, 2)
        self.coarse = ResidualBlock(width * 2, width * 3, 2)
        self.middle_projection = conv_norm(width * 2, width, 1)
        self.coarse_projection = conv_norm(width * 3, width * 2, 1)
        grid_side = image_size // 8
        grid_positions = grid_side**2
        self.embedding = nn.Sequential(
            nn.Linear(grid_positions * width * 3, 256, bias=False), nn.BatchNorm1d(256),
        )
        self.classifier = nn.Linear(256, classes, bias=False)
        self.local_weight = local_weight
        if local_weight:
            self.local_projection = conv_norm(width * 3, 48, 1)
        self.relation = None
        if learned_relation:
            self.relation = nn.Sequential(nn.Linear(2 * grid_positions, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.relation[-1].weight)
            nn.init.zeros_(self.relation[-1].bias)
        coordinates = torch.arange(grid_side)
        positions = torch.cartesian_prod(coordinates, coordinates).float()
        offset = positions[:, None] - positions[None, :]
        # 以 5×5 网格为基准缩放位移代价，使不同分辨率下的相对位移可比。
        squared_distance = offset.square().sum(dim=-1)
        relative_scale = (5 / grid_side) ** 2
        cost = 0.035 * relative_scale * squared_distance
        self.register_buffer("position_cost", cost, persistent=False)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """返回每张图的单位全局向量及可选的栅格单位向量。
        Args:
            images (torch.Tensor): [batch, channel, height, width] 图像。
        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: [batch, feature] 全局�嵌入和 [batch, patch, feature] 局部特征（可选）。
        """
        stem_features = self.stem(images)
        fine = self.fine(stem_features)
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        # 两个尺度对齐到同一栅格后沿通道拼接。
        mid_grid = F.avg_pool2d(self.middle_projection(middle), 2)
        coarse_grid = self.coarse_projection(coarse)
        grid = torch.cat((mid_grid, coarse_grid), dim=1)
        projected = self.embedding(grid.flatten(1))
        global_features = F.normalize(projected, dim=-1)
        local_features = None
        if self.local_weight:
            local_grid = self.local_projection(grid)
            descriptors = local_grid.flatten(2).transpose(1, 2)
            local_features = F.normalize(descriptors, dim=-1)
        return global_features, local_features

    def similarities(
        self,
        query: torch.Tensor,
        support: torch.Tensor,
        query_local: torch.Tensor | None,
        support_local: torch.Tensor | None,
    ) -> torch.Tensor:
        """为每组任务返回 [query, support] 的成对全局与局部融合分数。
        Args:
            query (torch.Tensor): [query, feature] 查询嵌入。
            support (torch.Tensor): [support, feature] 支持嵌入。
            query_local (torch.Tensor | None): [query, patch, feature] 查询局部特征。
            support_local (torch.Tensor | None): [support, patch, feature] 支持局部特征。
        Returns:
            torch.Tensor: [query, support] 每个候选的得分。
        """
        global_scores = query @ support.transpose(-2, -1)
        if query_local is None or support_local is None:
            return global_scores
        episode_count, query_count, grid_positions, _ = query_local.shape
        support_count = support_local.size(1)
        query_patches = query_local.flatten(1, 2)
        support_patches = support_local.flatten(1, 2)
        patch_scores = query_patches @ support_patches.transpose(-2, -1)
        patch_scores = patch_scores.reshape(episode_count, query_count, grid_positions, support_count, grid_positions)
        position_cost = self.position_cost.to(patch_scores.device)
        patch_scores = patch_scores.transpose(2, 3) - position_cost
        # 双向取最佳栅格对应，使多余和遗漏的笔画都能影响分数。
        query_match = patch_scores.amax(-1)
        support_match = patch_scores.amax(-2)
        local_scores = 0.5 * (query_match.mean(-1) + support_match.mean(-1))
        if self.relation is not None:
            # 用和与绝对差构造对称特征，使交换两张图后的修正值相同。
            match_sum = query_match + support_match
            match_difference = (query_match - support_match).abs()
            relation_features = torch.cat((match_sum, match_difference), dim=-1)
            correction = self.relation(relation_features).squeeze(-1)
            local_scores = local_scores + correction
        global_weight = 1 - self.local_weight
        scores = global_weight * global_scores + self.local_weight * local_scores
        return scores

    def training_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        """使用单位类别权重计算训练辅助头的余弦 logits。
        Args:
            embeddings (torch.Tensor): [batch, feature] 全局嵌入。
        Returns:
            torch.Tensor: [batch, classes] 每个候选的 logits。
        """
        class_weights = F.normalize(self.classifier.weight, dim=-1)
        cosine_scores = F.linear(embeddings, class_weights)
        logits = 24.0 * cosine_scores
        return logits
