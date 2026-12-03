"""按 Koch 参数范围生成可复现的单图仿射变换。"""

import math
import random

import torch
from torch.nn import functional as F

from .data import ORIGINAL_IMAGE_SIZE


def _affine_component(rng: random.Random, minimum: float, maximum: float, identity: float) -> float:
    """以 0.5 的概率启用一个仿射分量。

    Args:
        rng (random.Random): 用于决定是否启用及抽取数值的随机数生成器。
        minimum (float): 启用时均匀抽样区间的下界。
        maximum (float): 启用时均匀抽样区间的上界。
        identity (float): 分量未启用时使用的恒等值。

    Returns:
        float: 抽取的仿射参数或恒等值。
    """
    value = identity
    if rng.random() < 0.5:
        value = rng.uniform(minimum, maximum)
    return value


def distort_image(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """对单张图像独立采样仿射分量，并用双线性插值变换。

    Args:
        image (torch.Tensor): 形状为 (1, H, W) 的预处理灰度图像。
        rng (random.Random): 用于采样旋转、双轴剪切、缩放和平移的随机数生成器。

    Returns:
        torch.Tensor: 与输入形状相同的仿射变换结果，边界外填零。
    """
    angle_degrees = _affine_component(rng, -10.0, 10.0, 0.0)
    angle = math.radians(angle_degrees)
    shear_x = _affine_component(rng, -0.3, 0.3, 0.0)
    shear_y = _affine_component(rng, -0.3, 0.3, 0.0)
    scale_x = _affine_component(rng, 0.8, 1.2, 1.0)
    scale_y = _affine_component(rng, 0.8, 1.2, 1.0)
    translate_x = _affine_component(rng, -2.0, 2.0, 0.0)
    translate_y = _affine_component(rng, -2.0, 2.0, 0.0)

    # 围绕图像中心变换。affine_grid 使用输出到输入的归一化坐标。
    cosine = math.cos(angle)
    sine = math.sin(angle)
    rotation = image.new_tensor([[cosine, -sine], [sine, cosine]])
    shear_scale = image.new_tensor([[scale_x, shear_x], [shear_y, scale_y]])
    transform = rotation @ shear_scale
    inverse_transform = torch.linalg.inv(transform)
    # 将 §3.2 的平移范围按 105×105 原图像素解释，两种网格使用同一相对位移。
    normalized_x = 2.0 * translate_x / ORIGINAL_IMAGE_SIZE
    normalized_y = 2.0 * translate_y / ORIGINAL_IMAGE_SIZE
    offset = image.new_tensor([[normalized_x], [normalized_y]])
    inverse_offset = -(inverse_transform @ offset)
    matrix = torch.cat((inverse_transform, inverse_offset), dim=1).unsqueeze(0)
    image_batch = image.unsqueeze(0)
    grid = F.affine_grid(matrix, image_batch.shape, align_corners=False)
    output = F.grid_sample(image_batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    distorted_image = output.squeeze(0)
    return distorted_image
