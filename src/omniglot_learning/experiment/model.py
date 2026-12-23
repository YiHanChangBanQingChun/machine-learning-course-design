"""Omniglot 字符匹配使用的共享多尺度空间编码器。"""

import torch
from torch import nn
from torch.nn import functional as F


def conv_norm(in_channels: int, out_channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    """构建卷积和批归一化，使用对称填充保持特征中心对齐。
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
        combined = residual + shortcut
        updated = F.relu(combined)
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
        """建立多尺度卷积、全局向量及可选的局部匹配分支。

        Args:
            classes: 辅助分类的训练类别数，启用方向类别时包含四个方向。
            width: 主干首层的基础通道数。
            local_weight: 局部匹配分数的融合权重。零表示只使用全局分数。
            image_size: 居中预处理后的方形输入边长，取 40 或 56。
            learned_relation: 是否为局部匹配增加可学习的对称修正项。
        """
        super().__init__()
        middle_channels = width * 2
        coarse_channels = width * 3
        grid_side = image_size // 8
        grid_positions = grid_side * grid_side
        global_input_dim = grid_positions * coarse_channels
        self.stem = nn.Sequential(conv_norm(1, width, 5, 2), nn.ReLU())
        self.fine = ResidualBlock(width, width, 1)
        self.middle = ResidualBlock(width, middle_channels, 2)
        self.coarse = ResidualBlock(middle_channels, coarse_channels, 2)
        self.middle_projection = conv_norm(middle_channels, width, 1)
        self.coarse_projection = conv_norm(coarse_channels, middle_channels, 1)
        self.embedding = nn.Sequential(
            nn.Linear(global_input_dim, 256, bias=False), nn.BatchNorm1d(256),
        )
        self.classifier = nn.Linear(256, classes, bias=False)
        self.local_weight = local_weight
        if local_weight:
            self.local_projection = conv_norm(coarse_channels, 48, 1)
        self.relation = None
        if learned_relation:
            relation_input_dim = 2 * grid_positions
            self.relation = nn.Sequential(nn.Linear(relation_input_dim, 64), nn.GELU(), nn.Linear(64, 1))
            # 开始训练时的修正项为零，初始分数等于双向局部匹配。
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
            [B, 256] 的全局嵌入，以及可选的 [B, P, 48] 局部描述子。
        """
        stem_features = self.stem(images)
        fine_features = self.fine(stem_features)
        middle_features = self.middle(fine_features)
        coarse_features = self.coarse(middle_features)
        # 两个尺度对齐到同一栅格后沿通道拼接。
        middle_projection = self.middle_projection(middle_features)
        middle_grid = F.avg_pool2d(middle_projection, 2)
        coarse_grid = self.coarse_projection(coarse_features)
        grid = torch.cat((middle_grid, coarse_grid), dim=1)
        flat_grid = grid.flatten(1)
        projected = self.embedding(flat_grid)
        global_features = F.normalize(projected, dim=-1)
        local_features = None
        if self.local_weight:
            local_grid = self.local_projection(grid)
            flat_local_grid = local_grid.flatten(2)
            descriptors = flat_local_grid.transpose(1, 2)
            local_features = F.normalize(descriptors, dim=-1)
        return global_features, local_features

    def similarities(
        self,
        query: torch.Tensor,
        support: torch.Tensor,
        query_local: torch.Tensor | None,
        support_local: torch.Tensor | None,
    ) -> torch.Tensor:
        """为每组任务返回 [episode, query, support] 融合分数。

        Args:
            query: [E, Q, D] 查询图全局单位嵌入。
            support: [E, S, D] 支持图全局单位嵌入。
            query_local: [E, Q, P, D_local] 查询图局部单位描述子，可为 None。
            support_local: [E, S, P, D_local] 支持图局部单位描述子，可为 None。

        Returns:
            torch.Tensor: [E, Q, S] 融合相似度分数。
        """
        global_scores, local_scores = self.similarity_terms(query, support, query_local, support_local)
        if local_scores is None:
            return global_scores
        global_weight = 1 - self.local_weight
        scores = global_weight * global_scores + self.local_weight * local_scores
        return scores

    def similarity_terms(
        self,
        query: torch.Tensor,
        support: torch.Tensor,
        query_local: torch.Tensor | None,
        support_local: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """计算融合前的全局余弦与局部匹配，输出形状均为 [E, Q, S]。
        Args:
            query (torch.Tensor): [E, Q, D] 查询图全局单位嵌入。
            support (torch.Tensor): [E, S, D] 支持图全局单位嵌入。
            query_local (torch.Tensor | None): [E, Q, P, D_local] 查询图局部单位描述子。
            support_local (torch.Tensor | None): [E, S, P, D_local] 支持图局部单位描述子。
        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: 全局余弦分数和可选的局部匹配分数。
        """
        support_transposed = support.transpose(-2, -1)
        global_scores = query @ support_transposed
        if query_local is None or support_local is None:
            return global_scores, None
        episode_count, query_count, grid_positions, _ = query_local.shape
        support_count = support_local.size(1)
        query_patches = query_local.flatten(1, 2)
        support_patches = support_local.flatten(1, 2)
        support_patches_transposed = support_patches.transpose(-2, -1)
        patch_scores = query_patches @ support_patches_transposed
        patch_scores = patch_scores.reshape(
            episode_count, query_count, grid_positions, support_count, grid_positions,
        )
        position_cost = self.position_cost.to(patch_scores.device)
        # [E, Q, S, P_query, P_support] 的末两轴与位置代价矩阵对齐。
        aligned_scores = patch_scores.transpose(2, 3)
        patch_scores = aligned_scores - position_cost
        # 双向取最佳栅格对应，使多余和遗漏的笔画都能影响分数。
        query_match = patch_scores.amax(-1)
        support_match = patch_scores.amax(-2)
        mean_query_match = query_match.mean(dim=-1)
        mean_support_match = support_match.mean(dim=-1)
        local_scores = 0.5 * (mean_query_match + mean_support_match)
        if self.relation is not None:
            # 用和与绝对差构造对称特征，使交换两张图后的修正值相同。
            match_sum = query_match + support_match
            signed_difference = query_match - support_match
            match_difference = signed_difference.abs()
            relation_features = torch.cat((match_sum, match_difference), dim=-1)
            relation_scores = self.relation(relation_features)
            correction = relation_scores.squeeze(-1)
            local_scores = local_scores + correction
        return global_scores, local_scores

    def training_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        """使用单位类别权重计算训练辅助头的余弦 logits。
        Args:
            embeddings (torch.Tensor): [batch, feature] 全局嵌入。
        Returns:
            torch.Tensor: [batch, classes] 每个候选的 logits。
        """
        class_weights = F.normalize(self.classifier.weight, dim=-1)
        cosine_scores = F.linear(embeddings, class_weights)
        # 固定比例放大全局余弦的动态范围，供训练辅助交叉熵使用。
        logits = 24.0 * cosine_scores
        return logits
