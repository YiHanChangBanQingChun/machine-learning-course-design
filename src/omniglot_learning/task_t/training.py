"""闭集 ViT 对照使用的训练图平移和 AdamW 逐轮学习率。"""

from math import cos, pi
import random

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from ..task4.data import ClassificationDataset
from .config import AdamWConfig


class TranslatedTrainingDataset(Dataset):
    """在一轮训练中对每张字符图施加固定的随机整像素位移。"""

    def __init__(self, dataset: ClassificationDataset, max_pixels: int, seed: int) -> None:
        """为每个训练索引采样位移，位移独立于样本访问次序。

        Args:
            dataset (ClassificationDataset): 原训练样本与标签。
            max_pixels (int): 横、纵坐标各自允许的最大位移，单位为像素。
            seed (int): 由运行种子和轮次确定的增强种子。
        """
        self.dataset = dataset
        self.max_pixels = max_pixels
        rng = random.Random(seed)
        self.offsets = []
        for _ in range(len(dataset)):
            dx = rng.randint(-max_pixels, max_pixels)
            dy = rng.randint(-max_pixels, max_pixels)
            self.offsets.append((dx, dy))

    def __len__(self) -> int:
        """返回原训练图像数，每个索引仍对应一张图像。
        
        Returns:
            int: 原训练图像数。
        """
        image_count = len(self.dataset)
        return image_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """移动笔画，边界处补零值背景并保持原类别标签。
        
        Args:
            index (int): 图像索引。

        Returns:
            tuple[torch.Tensor, int]: 移动后的图像和对应的类别标签。
        """
        image, target = self.dataset[index]
        dx, dy = self.offsets[index]
        if dx == 0 and dy == 0:
            return image, target

        # 像素归一化后背景为 0。向右、向下为正位移，裁剪起点向相反方向移动。
        padding = self.max_pixels
        padded = F.pad(image, (padding, padding, padding, padding))
        top = padding - dy
        left = padding - dx
        height, width = image.shape[-2:]
        bottom = top + height
        right = left + width
        translated = padded[..., top:bottom, left:right]
        return translated, target


def adamw_learning_rate(settings: AdamWConfig, epoch: int, max_epochs: int) -> float:
    """按绝对轮次计算线性预热和余弦衰减，续训无需额外调度器状态。

    Args:
        settings (AdamWConfig): 预热轮次以及峰值、最低学习率。
        epoch (int): 当前轮次，从 1 开始。
        max_epochs (int): 配置的总轮次上限，也是余弦衰减终点。

    Returns:
        float: 当前整轮使用的学习率。
    """
    if epoch <= settings.warmup_epochs:
        fraction = epoch / settings.warmup_epochs
        learning_rate = settings.learning_rate * fraction
    else:
        decay_epochs = max_epochs - settings.warmup_epochs
        fraction = (epoch - settings.warmup_epochs) / decay_epochs
        cosine_factor = 0.5 * (1 + cos(pi * fraction))
        learning_rate_range = settings.learning_rate - settings.min_learning_rate
        learning_rate = settings.min_learning_rate + learning_rate_range * cosine_factor
    return learning_rate
