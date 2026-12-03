"""任务 1 的孪生网络与加权绝对差评分层。"""

import torch
from torch import nn

from ..common.backbone import KochBackbone

OPTIMIZER_LAYERS = ("conv1", "conv2", "conv3", "conv4", "feature_layer", "similarity_layer")


class KochSiamese(nn.Module):
    """共享两个分支的权重，学习判断图像对是否属于相同字符。"""

    def __init__(self, architecture: str = "valid28") -> None:
        """构建共享编码器和无偏置的线性相似度层，并按论文初始化参数。

        Args:
            architecture (str): 共享编码器布局，可取 valid28、spatial28、spatial32 或 paper105。

        Raises:
            ValueError: 所选编码器布局未定义。
        """
        super().__init__()
        self.backbone = KochBackbone(architecture)
        self.similarity_layer = nn.Linear(4096, 1, bias=False)
        # 按论文 §3.2 学习部分的初始化说明，卷积和全连接权重使用不同的标准差。
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=0.2)
            if isinstance(layer, (nn.Conv2d, nn.Linear)) and layer.bias is not None:
                nn.init.normal_(layer.bias, mean=0.5, std=0.01)

    def score_embeddings(self, h_1: torch.Tensor, h_2: torch.Tensor) -> torch.Tensor:
        """计算两个嵌入逐坐标绝对差的可学习加权和。

        Args:
            h_1 (torch.Tensor): 第一组图像嵌入，末维为 4096。
            h_2 (torch.Tensor): 第二组图像嵌入，末维为 4096，其余维度须能与 h_1 广播。

        Returns:
            torch.Tensor: 每对嵌入的同类 logit，已移除评分层产生的末尾单元素维度。
        """
        feature_difference = h_1 - h_2
        absolute_difference = torch.abs(feature_difference)
        # 评分层的每个权重对应论文中的 α_j。
        weighted_difference = self.similarity_layer(absolute_difference)
        logits = weighted_difference.squeeze(-1)
        return logits

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> torch.Tensor:
        """使用共享编码器为一批图像对计算同类 logit。

        Args:
            x_1 (torch.Tensor): 第一组灰度图像，形状为 (B, 1, H, W)，边长与编码器一致。
            x_2 (torch.Tensor): 第二组灰度图像，与 x_1 具有相同形状和配对顺序。

        Returns:
            torch.Tensor: 形状为 (B,) 的原始评分，可传给 BCEWithLogitsLoss。
        """
        paired_images = torch.cat((x_1, x_2), dim=0)
        paired_embeddings = self.backbone(paired_images)
        h_1, h_2 = paired_embeddings.chunk(2, dim=0)
        logits = self.score_embeddings(h_1, h_2)
        return logits
