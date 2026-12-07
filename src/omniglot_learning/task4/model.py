"""单分支 CNN 分类器及最近邻评估所需的嵌入接口。"""

import torch
from torch import nn
from torch.nn import functional as F

from ..common.backbone import KochBackbone


class OmniglotClassifier(nn.Module):
    """由卷积编码器、ReLU 特征层和多类别线性分类头构成。"""

    def __init__(
        self, num_classes: int, embedding_dim: int = 128, *, architecture: str = "spatial28",
        backbone: nn.Module | None = None, encode_activation: bool = True,
    ) -> None:
        """构建普通分类器，分类头宽度由训练划分的类别数决定。

        Args:
            num_classes (int): 训练划分包含的字符类别数。
            embedding_dim (int): 分类头输入的特征维数。
            architecture (str): 卷积编码器布局，由输入尺寸决定。
            backbone (nn.Module | None): 可提供其他编码器。其 forward_features 应输出 (B, D)。
            encode_activation (bool): 最近邻特征是否经过分类头之前的 ReLU。默认沿用 CNN 口径。
        """
        super().__init__()
        use_koch_backbone = backbone is None
        if use_koch_backbone:
            backbone = KochBackbone(architecture, embedding_dim=embedding_dim)
        self.backbone = backbone
        self.activation = nn.ReLU()
        self.encode_activation = encode_activation
        self.classifier = nn.Linear(embedding_dim, num_classes)
        if use_koch_backbone:
            # Kaiming 初始化仅用于原 CNN。其他编码器自行初始化内部层。
            for layer in self.backbone.modules():
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """返回分类头和最近邻评估共同使用的特征，形状为 (B, D)。

        Args:
            images (torch.Tensor): 形状为 (B, 1, H, W) 的预处理灰度图。

        Returns:
            torch.Tensor: 经过 ReLU 的 (B, D) 特征，供分类头或最近邻评估使用。
        """
        features = self.backbone.forward_features(images)
        features = self.activation(features)
        return features

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """用 FP32 归一化特征，供 20-way 最近邻比较。

        Args:
            images (torch.Tensor): 用于新字符匹配的查询或候选图像批次。

        Returns:
            torch.Tensor: 沿特征维做 L2 归一化的 FP32 张量，形状为 (B, D)。
        """
        features = self.backbone.forward_features(images)
        if self.encode_activation:
            features = self.activation(features)
        features = features.float()
        embeddings = F.normalize(features, p=2, dim=-1)
        return embeddings

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """返回形状为 (B, C) 的 logits，直接交给多类交叉熵或取最大索引。

        Args:
            images (torch.Tensor): 待分类的灰度图像批次，形状为 (B, 1, H, W)。

        Returns:
            torch.Tensor: 形状为 (B, C) 的分类 logits，C 为训练字符类别数。
        """
        features = self.forward_features(images)
        logits = self.classifier(features)
        return logits
