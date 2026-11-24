"""Shared multi-scale spatial encoder for Omniglot character matching."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_norm(in_channels: int, out_channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = conv_norm(in_channels, out_channels, 3, stride)
        self.conv2 = conv_norm(out_channels, out_channels, 3)
        self.skip = (
            nn.Identity() if in_channels == out_channels and stride == 1
            else conv_norm(in_channels, out_channels, 1, stride)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.conv2(F.relu(self.conv1(images)))
        return F.relu(features + self.skip(images))


class SpatialEncoder(nn.Module):
    """Fuse fine and coarse spatial features, then learn global and local embeddings."""

    def __init__(
        self, classes: int, width: int = 32, local_weight: float = 0.0,
        image_size: int = 40, learned_relation: bool = False,
    ) -> None:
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
        positions = torch.cartesian_prod(torch.arange(grid_side), torch.arange(grid_side)).float()
        offset = positions[:, None] - positions[None, :]
        cost = 0.035 * (5 / grid_side)**2 * offset.square().sum(-1)
        self.register_buffer("position_cost", cost, persistent=False)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        middle = self.middle(self.fine(self.stem(images)))
        coarse = self.coarse(middle)
        mid_grid = F.avg_pool2d(self.middle_projection(middle), 2)
        coarse_grid = self.coarse_projection(coarse)
        grid = torch.cat((mid_grid, coarse_grid), dim=1)
        global_features = F.normalize(self.embedding(grid.flatten(1)), dim=-1)
        local_features = None
        if self.local_weight:
            local_features = F.normalize(self.local_projection(grid).flatten(2).transpose(1, 2), dim=-1)
        return global_features, local_features

    def similarities(
        self, query: torch.Tensor, support: torch.Tensor,
        query_local: torch.Tensor | None, support_local: torch.Tensor | None,
    ) -> torch.Tensor:
        global_scores = query @ support.transpose(-2, -1)
        if query_local is None or support_local is None:
            return global_scores
        episodes, queries, positions, _ = query_local.shape
        supports = support_local.size(1)
        patch_scores = query_local.flatten(1, 2) @ support_local.flatten(1, 2).transpose(-2, -1)
        patch_scores = patch_scores.reshape(episodes, queries, positions, supports, positions)
        patch_scores = patch_scores.transpose(2, 3) - self.position_cost.to(patch_scores.device)
        # Match in both directions so that extra and missing strokes both affect the score.
        query_match = patch_scores.amax(-1)
        support_match = patch_scores.amax(-2)
        local_scores = 0.5 * (query_match.mean(-1) + support_match.mean(-1))
        if self.relation is not None:
            # A symmetric correction can learn which spatial mismatches predict class changes.
            features = torch.cat((query_match + support_match, (query_match - support_match).abs()), dim=-1)
            local_scores = local_scores + self.relation(features).squeeze(-1)
        return (1 - self.local_weight) * global_scores + self.local_weight * local_scores

    def training_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        return 24.0 * F.linear(embeddings, F.normalize(self.classifier.weight, dim=-1))
