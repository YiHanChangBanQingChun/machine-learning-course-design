"""在训练设备上按索引读取单图、图像对或三元组并批量仿射。"""

from collections.abc import Iterator, Sequence
import random

import torch
from torch.nn import functional as F

from .augmentation import inverse_affine_matrices, sample_affine_components, warp_images
from .pairs import PairDataset
from .runtime import BatchSettings, make_loader


class BatchedImageGroups:
    """将图像库留在设备上，固定或逐轮更新训练记录及仿射矩阵。"""

    def __init__(
        self, images: torch.Tensor, device: torch.device, *, affine_source_images: torch.Tensor | None = None,
    ) -> None:
        """缓存模型输入图像。可提供同行索引的原图，用于先仿射再缩图。
        Args:
            images (torch.Tensor): 图像库张量，形状为 (N, C, H, W)。
            device (torch.device): 批量读取和仿射变换使用的设备。
            affine_source_images (torch.Tensor | None): 先仿射再缩图时使用的原分辨率图像库。
        """
        self.device = device
        self.images = images.to(device)
        self.affine_source_images = None
        if affine_source_images is not None:
            self.affine_source_images = affine_source_images.to(device)

    def prepare(self, image_groups: Sequence[tuple[int, ...]], count: int, seed: int) -> None:
        """登记基础记录，按增强副本索引为每个分支独立生成矩阵。

        Args:
            image_groups (Sequence): 每项含一张、两张或三张图在图像库中的索引。
            count (int): 含原始记录和仿射副本的有效记录数。
            seed (int): 此固定池或当前轮次使用的仿射种子起点。
        """
        base_count = len(image_groups)
        branch_count = len(image_groups[0])
        matrices = None
        if count > base_count:
            # 分块限制 Python 临时列表大小。图像对和三元组沿用逐图路径的种子。
            matrices = torch.empty((count, branch_count, 2, 3), dtype=torch.float32)
            matrices[:base_count] = torch.eye(2, 3, dtype=torch.float32)
            chunk_size = 4096
            for start in range(base_count, count, chunk_size):
                stop = min(start + chunk_size, count)
                first_seed = seed + start * branch_count
                last_seed = seed + stop * branch_count
                rows = []
                for image_seed in range(first_seed, last_seed):
                    rows.append(sample_affine_components(random.Random(image_seed)))
                components = torch.tensor(rows, dtype=torch.float32)
                chunk_matrices = inverse_affine_matrices(components)
                matrices[start:stop] = chunk_matrices.reshape(-1, branch_count, 2, 3)
            matrices = matrices.to(self.device)
        self.image_indices = torch.tensor(image_groups, dtype=torch.int64, device=self.device)
        self.base_count = base_count
        self.branch_count = branch_count
        self.count = count
        self.matrices = matrices

    def batches(
        self, settings: BatchSettings, seed: int,
    ) -> Iterator[tuple[tuple[torch.Tensor, ...], torch.Tensor]]:
        """按 DataLoader 的乱序顺序返回各图像分支和对应的基础记录索引。
        Args:
            settings (BatchSettings): 批大小和 CPU 加载进程配置。
            seed (int): 当前轮次的乱序种子。
        Returns:
            Iterator: 每个批次包含各分支图像张量及基础记录索引。
        """
        loader = make_loader(range(self.count), settings, seed, shuffle=True)
        for batch_indices in loader:
            batch_indices = batch_indices.to(self.device)
            base_indices = batch_indices % self.base_count
            # 按分支连续排列图像，使图像和逆变换矩阵顺序一致。
            branch_indices = self.image_indices[base_indices].transpose(0, 1)
            image_indices = branch_indices.reshape(-1)
            images = self.images[image_indices]
            if self.matrices is not None:
                branch_matrices = self.matrices[batch_indices].transpose(0, 1)
                matrices = branch_matrices.reshape(-1, 2, 3)
                if self.affine_source_images is None:
                    distorted = warp_images(images, matrices)
                else:
                    source_images = self.affine_source_images[image_indices]
                    warped_images = warp_images(source_images, matrices)
                    distorted = F.interpolate(
                        warped_images, size=images.shape[-2:], mode="bilinear", align_corners=False, antialias=True,
                    )
                # 基础记录直接读取原图，避免经过恒等网格后的插值舍入。
                augmented = batch_indices >= self.base_count
                augmented_images = augmented.repeat(self.branch_count).reshape(-1, 1, 1, 1)
                images = torch.where(augmented_images, distorted, images)
            if self.device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            branches = images.chunk(self.branch_count, dim=0)
            yield branches, base_indices

    def image_batches(self, settings: BatchSettings, seed: int) -> Iterator[tuple[torch.Tensor, ...]]:
        """三元组的损失从分支关系确定，只返回图像，不附加类别标签。
        Args:
            settings (BatchSettings): 批大小和 CPU 加载进程配置。
            seed (int): 当前轮次的乱序种子。
        Returns:
            Iterator: 每个批次按分支顺序排列的图像张量。
        """
        for branches, _ in self.batches(settings, seed):
            yield branches


class BatchedTrainingPairs:
    """将同类标签与共享批量图像加载器返回的两条分支对齐。"""

    def __init__(
        self, pairs: PairDataset, device: torch.device, *, affine_source_images: torch.Tensor | None = None,
    ) -> None:
        """复用固定配对池、标签及其仿射种子，准备每轮都会使用的索引。
        Args:
            pairs (PairDataset): 提供图像索引、同类标签和仿射种子的配对池。
            device (torch.device): 批量读取和仿射变换使用的设备。
            affine_source_images (torch.Tensor | None): 先仿射再缩图时使用的原分辨率图像库。
        """
        image_groups = []
        for pair in pairs.pair_records:
            image_groups.append((pair.image_index_1, pair.image_index_2))
        self.groups = BatchedImageGroups(
            pairs.corpus.images, device, affine_source_images=affine_source_images,
        )
        self.groups.prepare(image_groups, len(pairs), pairs.seed)
        self.labels = pairs.labels[:len(image_groups)].to(device)

    def update(self, pairs: PairDataset) -> None:
        """用新的配对池替换记录和仿射矩阵，复用已上传到设备的图像库。

        Args:
            pairs (PairDataset): 与当前池配对数相同的新配对池，逐轮重采样时使用。
        """
        image_groups = []
        for pair in pairs.pair_records:
            image_groups.append((pair.image_index_1, pair.image_index_2))
        self.groups.prepare(image_groups, len(pairs), pairs.seed)
        self.labels = pairs.labels[:len(image_groups)].to(self.groups.device)

    def batches(self, settings: BatchSettings, seed: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """按给定轮次种子返回第一分支、第二分支和同类标签。
        Args:
            settings (BatchSettings): 批大小和 CPU 加载进程配置。
            seed (int): 当前轮次的乱序种子。
        Returns:
            Iterator: 每个批次的两条图像分支及同类标签张量。
        """
        for branches, base_indices in self.groups.batches(settings, seed):
            x_1, x_2 = branches
            labels = self.labels[base_indices]
            yield x_1, x_2, labels
