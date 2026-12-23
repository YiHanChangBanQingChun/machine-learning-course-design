"""闭集 ViT 对照使用的训练图平移、随机仿射和 AdamW 逐轮学习率。"""

from collections.abc import Iterator
from math import ceil, cos, pi
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from ..common.augmentation import inverse_affine_matrices, warp_images
from ..common.runtime import BatchSettings
from ..task4.data import ClassificationDataset
from .config import AffineConfig, AdamWConfig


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


def sample_affine_components(count: int, seed: int, settings: AffineConfig, image_size: int) -> torch.Tensor:
    """批量采样仿射分量，供 inverse_affine_matrices 构造逆变换矩阵。

    每个分量以 settings.component_probability 的概率启用，启用时在对应区间内
    均匀抽样，否则取恒等值。旋转与缩放围绕图像中心，平移按输入边长换算为
    归一化坐标，因此 28×28 与 81×81 使用相同的相对范围。

    Args:
        count (int): 需要采样的图像数。
        seed (int): 本轮采样的随机种子。
        settings (AffineConfig): 各分量范围与启用概率。
        image_size (int): 输入图边长，用于把平移换算为归一化坐标。

    Returns:
        torch.Tensor: 形状为 (count, 8) 的仿射分量，列依次为旋转余弦和正弦、
        两轴缩放、两轴剪切、两轴归一化平移。
    """
    rng = np.random.default_rng(seed)

    def component(minimum: float, maximum: float, identity: float) -> np.ndarray:
        """按固定概率启用一个分量，启用时在区间内均匀抽样。
        Args:
            minimum (float): 抽样下界。
            maximum (float): 抽样上界。
            identity (float): 未启用分量时填入的恒等值。
        Returns:
            np.ndarray: 形状为 (count,) 的分量数组。
        """
        values = rng.uniform(minimum, maximum, count)
        enabled = rng.random(count) < settings.component_probability
        components = np.where(enabled, values, identity)
        return components

    angle = np.radians(
        component(-settings.max_rotation_degrees, settings.max_rotation_degrees, 0.0)
    )
    cosine = np.cos(angle)
    sine = np.sin(angle)
    shear_x = component(-settings.max_shear, settings.max_shear, 0.0)
    shear_y = component(-settings.max_shear, settings.max_shear, 0.0)
    scale_x = component(settings.min_scale, settings.max_scale, 1.0)
    scale_y = component(settings.min_scale, settings.max_scale, 1.0)
    translate_x = component(-settings.max_translation_fraction, settings.max_translation_fraction, 0.0)
    translate_y = component(-settings.max_translation_fraction, settings.max_translation_fraction, 0.0)
    # 归一化坐标跨度为 2，像素平移需除以边长后乘 2。
    normalized_x = 2.0 * translate_x
    normalized_y = 2.0 * translate_y
    components = np.stack(
        (cosine, sine, scale_x, scale_y, shear_x, shear_y, normalized_x, normalized_y), axis=1,
    )
    tensor = torch.from_numpy(components).to(torch.float32)
    return tensor


class AffineTrainingLoader:
    """在每个训练轮次重新采样仿射，并在训练设备上按批变形图像。

    每次训练开始前为整个训练集采样一套旋转、剪切、缩放和平移，按轮次种子
    打乱顺序后逐批读取原图并在设备上做双线性仿射。验证和测试仍使用原图。
    """

    def __init__(
        self,
        dataset: ClassificationDataset,
        device: torch.device,
        settings: BatchSettings,
        seed: int,
        affine: AffineConfig,
        translation_pixels: int = 0,
        *,
        shuffle_seed: int | None = None,
    ) -> None:
        """缓存训练图索引并检查增强只作用于训练划分。

        Args:
            dataset (ClassificationDataset): 提供训练图像与类别的数据集。
            device (torch.device): 仿射计算所用设备。
            settings (BatchSettings): 提供批大小的训练配置。
            seed (int): 本轮仿射参数与整像素平移的随机种子。
            affine (AffineConfig): 随机仿射的范围与启用概率。
            translation_pixels (int): 仿射之后再做整像素平移的上限。
            shuffle_seed (int | None): 本轮批次顺序的种子，省略时沿用 seed。

        Raises:
            ValueError: 数据集不是训练划分，或平移上限超出有效范围。
        """
        if dataset.split_name != "train":
            raise ValueError("仿射训练加载只用于分类训练集")
        image_size = dataset.corpus.images.shape[-1]
        if type(translation_pixels) is not int or not 0 <= translation_pixels < image_size // 2:
            raise ValueError(f"translation_pixels 需要是 0 至 {image_size // 2 - 1} 的整数")
        self.images = dataset.corpus.images
        self.image_indices = torch.tensor(dataset.image_indices, dtype=torch.int64)
        self.labels = torch.tensor(dataset._labels, dtype=torch.int64)
        self.device = device
        self.batch_size = settings.batch_size
        self.seed = seed
        # 打乱顺序与仿射采样分开，换用增强方式时不改变训练图像的批次顺序。
        if shuffle_seed is None:
            self.shuffle_seed = seed
        else:
            self.shuffle_seed = shuffle_seed
        self.affine = affine
        self.translation_pixels = translation_pixels
        self.image_size = image_size
        self.count = len(self.image_indices)

    def __len__(self) -> int:
        """返回本轮的批次数。

        Returns:
            int: 向上取整的训练批次数。
        """
        batch_count = ceil(self.count / self.batch_size)
        return batch_count

    def _translation_offsets(self) -> torch.Tensor:
        """为每张训练图采样整像素平移，返回形状为 (count, 2) 的偏移。
        Returns:
            torch.Tensor: 形状为 (count, 2) 的浮点平移张量。
        """
        rng = np.random.default_rng(self.seed + 1)
        offsets = rng.integers(
            -self.translation_pixels, self.translation_pixels + 1, size=(self.count, 2),
        )
        tensor = torch.from_numpy(offsets).to(torch.float32)
        return tensor

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """按本轮种子打乱并返回变形后的图像批次和类别标签。"""
        generator = torch.Generator()
        generator.manual_seed(self.shuffle_seed)
        order = torch.randperm(self.count, generator=generator)
        matrices = inverse_affine_matrices(
            sample_affine_components(self.count, self.seed, self.affine, self.image_size)
        )
        if self.translation_pixels:
            offsets = self._translation_offsets()
            # 归一化坐标的位移是像素位移的 2/边长，方向与平移数据增强一致。
            matrices[:, 0, 2] += -2.0 * offsets[:, 0] / self.image_size
            matrices[:, 1, 2] += -2.0 * offsets[:, 1] / self.image_size
        for start in range(0, self.count, self.batch_size):
            batch = order[start:start + self.batch_size]
            images = self.images[self.image_indices[batch]].to(self.device)
            distorted = warp_images(images, matrices[batch].to(self.device))
            yield distorted, self.labels[batch].to(self.device)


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
