"""三分支共享编码器、平方欧氏距离和三元组损失。"""

import torch
from torch import nn
from torch.nn import functional as F

from ..common.backbone import KochBackbone
from ..task_t.model import VIT_ARCHITECTURES, VisionTransformerBackbone


class TripletNetwork(nn.Module):
    """用同一套 CNN 编码锚点、正样本和负样本。"""

    def __init__(self, embedding_dim: int = 128, *, architecture: str = "spatial28") -> None:
        """构建共享的课程尺寸或论文尺寸编码器。

        Args:
            embedding_dim (int): 单张图像的嵌入维数。
            architecture (str): 编码器布局，可取 spatial28、paper81 或 paper105。
        """
        super().__init__()
        if architecture in VIT_ARCHITECTURES:
            # Transformer 扩展沿用任务 4 的 81×81 轻量 ViT 编码器，输出 128 维特征。
            self.backbone = VisionTransformerBackbone(architecture)
        else:
            self.backbone = KochBackbone(architecture, embedding_dim=embedding_dim)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """将一批 (B, 1, H, W) 图像编码为 (B, D) 的归一化嵌入。

        Args:
            images (torch.Tensor): 形状为 (B, 1, H, W) 的一批预处理灰度图。

        Returns:
            torch.Tensor: 形状为 (B, D) 的 FP32 单位归一化嵌入。
        """
        features = self.backbone.forward_features(images)
        # 混合精度下也以 FP32 计算归一化和平方距离。
        features = features.float()
        embeddings = F.normalize(features, p=2, dim=-1)
        return embeddings

    def forward(
        self, x_a: torch.Tensor, x_p: torch.Tensor, x_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回每个锚点与正、负样本的平方欧氏距离。

        Args:
            x_a (torch.Tensor): 形状为 (B, 1, H, W) 的锚点图像批次。
            x_p (torch.Tensor): 与锚点逐项对应的同类图像，形状与 x_a 一致。
            x_n (torch.Tensor): 与锚点逐项对应的异类图像，形状与 x_a 一致。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 形状均为 (B,) 的正、负平方距离。
        """
        images = torch.cat((x_a, x_p, x_n), dim=0)
        embeddings = self.encode(images)
        h_a, h_p, h_n = embeddings.chunk(3, dim=0)
        d_ap, d_an = triplet_squared_distances(h_a, h_p, h_n)
        return d_ap, d_an


def triplet_squared_distances(
    h_a: torch.Tensor, h_p: torch.Tensor, h_n: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对每行嵌入计算锚点到正样本及负样本的平方欧氏距离。

    Args:
        h_a (torch.Tensor): 形状为 (B, D) 的锚点嵌入。
        h_p (torch.Tensor): 与锚点逐行配对的同类嵌入。
        h_n (torch.Tensor): 与锚点逐行配对的异类嵌入。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 依次为锚点到正样本、到负样本的平方欧氏距离，形状均为 (B,)。
    """
    positive_difference = h_a - h_p
    negative_difference = h_a - h_n
    d_ap = positive_difference.square().sum(dim=-1)
    d_an = negative_difference.square().sum(dim=-1)
    return d_ap, d_an


def triplet_losses(d_ap: torch.Tensor, d_an: torch.Tensor, margin: float) -> torch.Tensor:
    """计算逐三元组损失，距离差达到间隔后该三元组的损失为零。

    Args:
        d_ap (torch.Tensor): 锚点到同类正样本的平方欧氏距离。
        d_an (torch.Tensor): 锚点到异类负样本的平方欧氏距离，与 d_ap 对齐。
        margin (float): 期望的最小平方距离差。

    Returns:
        torch.Tensor: 与输入距离形状一致的逐三元组损失。
    """
    # d_ap、d_an 已是平方距离。只有负样本的距离优势不足时，损失才为正。
    margin_violation = d_ap - d_an + margin
    losses = torch.clamp_min(margin_violation, 0.0)
    return losses
