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


def sample_affine_components(rng: random.Random) -> tuple[float, ...]:
    """独立采样 Koch 仿射分量，并换算为构造仿射矩阵的数值。

    Args:
        rng (random.Random): 用于采样旋转、双轴剪切、缩放和平移的随机数生成器。

    Returns:
        tuple[float, ...]: 旋转的余弦和正弦、两轴缩放、剪切和归一化平移。
    """
    angle_degrees = _affine_component(rng, -10.0, 10.0, 0.0)
    angle = math.radians(angle_degrees)
    shear_x = _affine_component(rng, -0.3, 0.3, 0.0)
    shear_y = _affine_component(rng, -0.3, 0.3, 0.0)
    scale_x = _affine_component(rng, 0.8, 1.2, 1.0)
    scale_y = _affine_component(rng, 0.8, 1.2, 1.0)
    translate_x = _affine_component(rng, -2.0, 2.0, 0.0)
    translate_y = _affine_component(rng, -2.0, 2.0, 0.0)

    cosine = math.cos(angle)
    sine = math.sin(angle)
    # 将 §3.2 的平移范围按 105×105 原图像素解释，各种网格使用同一相对位移。
    normalized_x = 2.0 * translate_x / ORIGINAL_IMAGE_SIZE
    normalized_y = 2.0 * translate_y / ORIGINAL_IMAGE_SIZE
    components = (cosine, sine, scale_x, scale_y, shear_x, shear_y, normalized_x, normalized_y)
    return components


def inverse_affine_matrices(components: torch.Tensor) -> torch.Tensor:
    """批量构造围绕图像中心的仿射矩阵，坐标由输出映射到输入。

    Args:
        components (torch.Tensor): N×8 张量，各列对应 sample_affine_components 的结果。

    Returns:
        torch.Tensor: 形状为 (N, 2, 3) 的归一化逆变换矩阵。
    """
    cosine, sine, scale_x, scale_y, shear_x, shear_y, translate_x, translate_y = components.unbind(dim=1)
    rotation_entries = torch.stack((cosine, -sine, sine, cosine), dim=1)
    shear_scale_entries = torch.stack((scale_x, shear_x, shear_y, scale_y), dim=1)
    rotation = rotation_entries.reshape(-1, 2, 2)
    shear_scale = shear_scale_entries.reshape(-1, 2, 2)
    transform = rotation @ shear_scale
    inverse_transform = torch.linalg.inv(transform)
    offset = torch.stack((translate_x, translate_y), dim=1).unsqueeze(2)
    inverse_offset = -(inverse_transform @ offset)
    matrices = torch.cat((inverse_transform, inverse_offset), dim=2)
    return matrices


def warp_images(images: torch.Tensor, matrices: torch.Tensor) -> torch.Tensor:
    """双线性仿射变换一批图像，超出边界的像素填零。

    Args:
        images (torch.Tensor): 形状为 (N, 1, H, W) 的预处理灰度图像。
        matrices (torch.Tensor): 形状为 (N, 2, 3) 的归一化逆变换矩阵，每张图对应一组。

    Returns:
        torch.Tensor: 形状与输入相同的变换结果。
    """
    grid = F.affine_grid(matrices, images.shape, align_corners=False)
    distorted = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return distorted


def distort_image(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """对单张图采样仿射分量，沿用逐图路径的二维矩阵运算。

    Args:
        image (torch.Tensor): 形状为 (1, H, W) 的预处理灰度图像。
        rng (random.Random): 用于独立采样旋转、剪切、缩放和平移的随机数生成器。

    Returns:
        torch.Tensor: 与输入形状相同的仿射变换结果。
    """
    components = sample_affine_components(rng)
    cosine, sine, scale_x, scale_y, shear_x, shear_y, translate_x, translate_y = components
    rotation = image.new_tensor([[cosine, -sine], [sine, cosine]])
    shear_scale = image.new_tensor([[scale_x, shear_x], [shear_y, scale_y]])
    transform = rotation @ shear_scale
    inverse_transform = torch.linalg.inv(transform)
    offset = image.new_tensor([[translate_x], [translate_y]])
    inverse_offset = -(inverse_transform @ offset)
    matrix = torch.cat((inverse_transform, inverse_offset), dim=1).unsqueeze(0)
    image_batch = image.unsqueeze(0)
    output = warp_images(image_batch, matrix)
    distorted_image = output.squeeze(0)
    return distorted_image
