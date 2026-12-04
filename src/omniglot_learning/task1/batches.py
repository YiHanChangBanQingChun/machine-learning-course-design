"""按批次读取任务 1 的固定配对池，并在训练设备上执行仿射。"""

from collections.abc import Iterator
import random

import torch
from torch.nn import functional as F

from ..common.augmentation import inverse_affine_matrices, sample_affine_components, warp_images
from ..common.pairs import PairDataset
from ..common.runtime import BatchSettings, make_loader


def _prepare_affine_matrices(pairs: PairDataset, device: torch.device) -> torch.Tensor:
    """在 CPU 上预生成固定矩阵，然后把矩阵传到训练设备。

    Args:
        pairs (PairDataset): 包含基础对和仿射副本的固定训练池。
        device (torch.device): 执行训练和批量仿射的设备。

    Returns:
        torch.Tensor: 形状为 (有效对数, 2, 2, 3) 的仿射矩阵。每对按图像顺序存两组。
    """
    base_count = len(pairs.pair_records)
    pair_count = len(pairs)
    matrices = torch.empty((pair_count, 2, 2, 3), dtype=torch.float32)
    matrices[:base_count] = torch.eye(2, 3, dtype=torch.float32)
    # 分块生成随机参数，限制 Python 临时列表的大小。种子和单张加载入口共用。
    chunk_size = 4096
    for start in range(base_count, pair_count, chunk_size):
        stop = min(start + chunk_size, pair_count)
        rows = []
        for index in range(start, stop):
            seed_1, seed_2 = pairs.affine_seeds(index)
            rows.append(sample_affine_components(random.Random(seed_1)))
            rows.append(sample_affine_components(random.Random(seed_2)))
        components = torch.tensor(rows, dtype=torch.float32)
        chunk_matrices = inverse_affine_matrices(components)
        matrices[start:stop] = chunk_matrices.reshape(-1, 2, 2, 3)
    device_matrices = matrices.to(device)
    return device_matrices


class BatchedTrainingPairs:
    """缓存图像库、配对索引与仿射矩阵，每批只执行一次栅格变换。"""

    def __init__(
        self, pairs: PairDataset, device: torch.device, *, affine_source_images: torch.Tensor | None = None,
    ) -> None:
        """把训练所需的图像和索引放到选定设备，并准备固定仿射矩阵。

        Args:
            pairs (PairDataset): 提供基础配对、训练图像和增强种子的固定训练池。
            device (torch.device): 进行仿射和模型运算的设备。
            affine_source_images (torch.Tensor | None): 与图像库索引一致的原始尺寸图像。
                提供时只用于增强副本，基础对仍使用预处理后的图像。
        """
        self.device = device
        self.images = pairs.corpus.images.to(device)
        pair_indices = []
        for pair in pairs.pair_records:
            pair_indices.append((pair.image_index_1, pair.image_index_2))
        self.pair_indices = torch.tensor(pair_indices, dtype=torch.int64, device=device)
        self.labels = pairs.labels.to(device)
        self.base_count = len(pairs.pair_records)
        self.affine_source_images = None
        if affine_source_images is not None:
            self.affine_source_images = affine_source_images.to(device)
        self.matrices: torch.Tensor | None = None
        if pairs.affine_copies:
            self.matrices = _prepare_affine_matrices(pairs, device)

    def batches(self, settings: BatchSettings, seed: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """以与逐对 DataLoader 相同的种子和顺序，返回图像对及同类标签。

        Args:
            settings (BatchSettings): 加载批大小和取索引的进程数。
            seed (int): 当前训练轮的乱序种子。

        Yields:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 两组形状为 (B, 1, H, W) 的图像
                及形状为 (B,) 的同类标签。
        """
        pair_indices = range(len(self.labels))
        loader = make_loader(pair_indices, settings, seed, shuffle=True)
        for batch_indices in loader:
            batch_indices = batch_indices.to(self.device)
            base_indices = batch_indices % self.base_count
            # 先放完第一分支的图像，再放第二分支，矩阵也按同一顺序排列。
            branch_indices = self.pair_indices[base_indices].transpose(0, 1)
            image_indices = branch_indices.reshape(-1)
            images = self.images[image_indices]
            if self.matrices is not None:
                branch_matrices = self.matrices[batch_indices].transpose(0, 1)
                matrices = branch_matrices.reshape(-1, 2, 3)
                if self.affine_source_images is None:
                    distorted = warp_images(images, matrices)
                else:
                    # 复用相同的逆变换矩阵。原图仿射后，以抗混叠双线性插值缩到模型尺寸。
                    source_images = self.affine_source_images[image_indices]
                    warped_images = warp_images(source_images, matrices)
                    distorted = F.interpolate(
                        warped_images, size=images.shape[-2:], mode="bilinear", align_corners=False, antialias=True,
                    )
                # 直接取原始图，避免恒等网格插值造成舍入差。两组掩码分别对应孪生分支。
                augmented = batch_indices >= self.base_count
                augmented_images = augmented.repeat(2).reshape(-1, 1, 1, 1)
                images = torch.where(augmented_images, distorted, images)
            if self.device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            x_1, x_2 = images.chunk(2, dim=0)
            y = self.labels[batch_indices]
            yield x_1, x_2, y
