"""共享的 Koch 卷积编码器，支持课程尺寸与论文尺寸。"""

import torch
from torch import nn

ARCHITECTURE_IMAGE_SIZES = {
    "valid28": 28,
    "spatial28": 28,
    "spatial32": 32,
    "paper81": 81,
    "paper105": 105,
}

# Koch 图 4 的四次有效卷积与前三次池化依次得到的边长。
# 特征层及任务 1 的结构图共用这组尺寸。
PAPER_STAGE_SIZES = {
    "paper81": (72, 36, 30, 15, 12, 6, 3),
    "paper105": (96, 48, 42, 21, 18, 9, 6),
}


class KochBackbone(nn.Module):
    """提取灰度图像的卷积特征，默认输出任务 1 的 4096 维 sigmoid 特征。"""

    def __init__(self, architecture: str = "valid28", *, embedding_dim: int = 4096) -> None:
        """创建四层卷积、三次池化和全连接特征层。

        Args:
            architecture (str): 编码器布局，可取 ARCHITECTURE_IMAGE_SIZES 中的名称。
            embedding_dim (int): 全连接特征的维数，任务 1 沿用默认值 4096。

        Raises:
            ValueError: 所选编码器布局未定义。
        """
        super().__init__()
        self.architecture = architecture
        # 各布局采用相同的通道数和池化位置。
        if architecture == "valid28":
            # 原始课程基线的有效卷积，空间尺寸 28 → 12 → 5 → 2 → 1。
            self.conv1 = nn.Conv2d(1, 64, kernel_size=5)
            self.conv2 = nn.Conv2d(64, 128, kernel_size=3)
            self.conv3 = nn.Conv2d(128, 128, kernel_size=2)
            self.conv4 = nn.Conv2d(128, 256, kernel_size=2)
            flattened_features = 256
        elif architecture in ("spatial28", "spatial32"):
            # 三次池化后，28 输入保留 3×3，32 输入保留 4×4。卷积布局相同。
            self.conv1 = nn.Conv2d(1, 64, kernel_size=5, padding=2)
            self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
            self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
            image_size = ARCHITECTURE_IMAGE_SIZES[architecture]
            output_size = image_size // 8
            flattened_features = 256 * output_size * output_size
        elif architecture in PAPER_STAGE_SIZES:
            # 两种输入沿用图 4 的卷积核与池化。展平前分别保留 3×3 和 6×6。
            self.conv1 = nn.Conv2d(1, 64, kernel_size=10)
            self.conv2 = nn.Conv2d(64, 128, kernel_size=7)
            self.conv3 = nn.Conv2d(128, 128, kernel_size=4)
            self.conv4 = nn.Conv2d(128, 256, kernel_size=4)
            output_size = PAPER_STAGE_SIZES[architecture][-1]
            flattened_features = 256 * output_size * output_size
        else:
            raise ValueError(f"未知的 Koch 编码器：{architecture}")
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.feature_layer = nn.Linear(flattened_features, embedding_dim)
        self.sigmoid = nn.Sigmoid()

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """提取一批灰度图像的线性特征，供任务 1 的 sigmoid 或其他任务的输出层使用。

        Args:
            images (torch.Tensor): 形状为 (B, 1, H, W) 的图像批次，边长取所选布局的输入尺寸。

        Returns:
            torch.Tensor: 形状为 (B, D) 的线性特征，其中 D 为配置的特征维数。
        """
        features = self.conv1(images)
        features = self.relu(features)
        features = self.pool(features)
        features = self.conv2(features)
        features = self.relu(features)
        features = self.pool(features)
        features = self.conv3(features)
        features = self.relu(features)
        features = self.pool(features)
        features = self.conv4(features)
        features = self.relu(features)
        features = self.flatten(features)
        features = self.feature_layer(features)
        return features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """将一批灰度图像的线性特征转换为任务 1 使用的 sigmoid 特征。

        Args:
            images (torch.Tensor): 形状为 (B, 1, H, W) 的图像批次。

        Returns:
            torch.Tensor: 形状为 (B, D) 的 sigmoid 特征，任务 1 的 D 为 4096。
        """
        features = self.forward_features(images)
        embeddings = self.sigmoid(features)
        return embeddings
