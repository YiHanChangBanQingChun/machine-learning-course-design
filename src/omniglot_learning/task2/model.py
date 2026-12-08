"""任务 2 使用共享 CNN 和对比损失学习图像间的欧氏距离。"""

import torch
from torch import nn
from torch.nn import functional as F

from ..common.backbone import KochBackbone
from ..task_t.model import VIT_ARCHITECTURES, VisionTransformerBackbone


class ContrastiveSiamese(nn.Module):
    """将两个灰度图像输入映射到同一嵌入空间。"""

    def __init__(self, embedding_dim: int = 128, *, architecture: str = "spatial28") -> None:
        """使用相同的一套卷积层和全连接层编码两个分支的输入。

        Args:
            embedding_dim (int): 单张图像嵌入的维数。
            architecture (str): 编码器布局，可取 spatial28、paper81 或 paper105。
        """
        super().__init__()
        if architecture in VIT_ARCHITECTURES:
            # Transformer 扩展沿用任务 4 的 81×81 轻量 ViT 编码器，输出 128 维特征。
            self.backbone = VisionTransformerBackbone(architecture)
        else:
            self.backbone = KochBackbone(architecture, embedding_dim=embedding_dim)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """提取一批图像的 L2 归一化嵌入。

        Args:
            images (torch.Tensor): 形状为 (B, 1, H, W) 的图像批次。边长与编码器布局一致。

        Returns:
            torch.Tensor: 形状为 (B, D) 的 FP32 张量，每一行是对应图像的嵌入。
        """
        features = self.backbone.forward_features(images)
        # CUDA 混合精度只用于编码器，归一化和距离计算使用 FP32。
        features = features.float()
        embeddings = F.normalize(features, p=2, dim=-1)
        return embeddings

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> torch.Tensor:
        """计算每对图像的欧氏距离。

        Args:
            x_1 (torch.Tensor): 第一组灰度图像，形状为 (B, 1, H, W)。
            x_2 (torch.Tensor): 第二组灰度图像，形状与 x_1 一致。

        Returns:
            torch.Tensor: 形状为 (B,) 的距离，按图像对的原顺序排列。
        """
        paired_images = torch.cat((x_1, x_2), dim=0)
        paired_embeddings = self.encode(paired_images)
        h_1, h_2 = paired_embeddings.chunk(2, dim=0)
        difference = h_1 - h_2
        distances = torch.linalg.vector_norm(difference, ord=2, dim=-1)
        return distances


def contrastive_loss(distances: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    """计算一批图像对的平均对比损失。

    同类对最小化距离的平方，异类对仅在距离小于间隔时产生损失。

    Args:
        distances (torch.Tensor): 各图像对的欧氏距离，形状为 (B,)。
        labels (torch.Tensor): 配对标签，1 表示同类，0 表示异类。
        margin (float): 希望异类嵌入至少达到的欧氏距离。

    Returns:
        torch.Tensor: 批次平均损失，可用于反向传播。
    """
    y = labels.to(dtype=distances.dtype)
    positive_loss = y * distances.square()
    # 只有距离低于间隔的异类对受到惩罚。标签掩码让同类对只贡献平方距离项。
    margin_violation = torch.clamp_min(margin - distances, 0.0)
    negative_loss = (1.0 - y) * margin_violation.square()
    losses = positive_loss + negative_loss
    mean_loss = losses.mean()
    return mean_loss
