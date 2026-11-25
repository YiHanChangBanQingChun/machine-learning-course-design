"""Image normalization and same-alphabet episodic training."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from omniglot_learning.common.data import WAYS, Corpus, Split, load_data

IMAGE_SIZE = 40


def load_experiment_data(root: Path, image_size: int = IMAGE_SIZE) -> tuple[Corpus, Split, Split, Split]:
    """沿用任务 1 的划分和图像编号，按墨迹边界裁剪并居中。"""
    corpus, train, validation, test = load_data(root, image_size=105)
    pixels = np.zeros((len(corpus.relative_paths), 1, image_size, image_size), dtype=np.float32)
    ink_size = round(image_size * 0.85)
    for index, source in enumerate(corpus.images[:, 0].numpy()):
        rows, columns = np.nonzero(source >= 0.25)
        if not rows.size:
            continue
        ink_rows = slice(rows.min(), rows.max() + 1)
        ink_columns = slice(columns.min(), columns.max() + 1)
        crop = source[ink_rows, ink_columns]
        height, width = crop.shape
        scale = ink_size / max(height, width)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        image = Image.fromarray((255 * crop).round().astype(np.uint8))
        resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        top = (image_size - resized_height) // 2
        left = (image_size - resized_width) // 2
        bottom = top + resized_height
        right = left + resized_width
        gray_values = np.asarray(resized) / 255.0
        pixels[index, 0, top:bottom, left:right] = gray_values
    normalized_corpus = Corpus(torch.from_numpy(pixels), corpus.relative_paths)
    return normalized_corpus, train, validation, test


class TrainEpisodes:
    """Sample one support and several distinct queries for each chosen class.

    Sample alphabets uniformly. For alphabets with fewer than 20 characters,
    retain every class and fill the remaining slots with other training classes.
    """

    def __init__(self, split: Split, queries: int) -> None:
        """索引训练字符、各字符的图像及可补入任务的其他字符。"""
        self.queries = queries
        self.alphabet_classes = []
        self.other_classes = []
        by_alphabet = defaultdict(list)
        pictures = []
        for alphabet, characters in split.alphabets.items():
            for drawers in characters.values():
                by_alphabet[alphabet].append(len(pictures))
                pictures.append(list(drawers.values()))
        self.pictures = np.array(pictures)
        self.class_count = len(pictures)
        all_classes = np.arange(self.class_count)
        for classes in by_alphabet.values():
            self.alphabet_classes.append(np.array(classes))
            self.other_classes.append(np.setdiff1d(all_classes, classes))

    def sample(self, rng: np.random.Generator, episodes: int) -> tuple[np.ndarray, np.ndarray]:
        """生成 [episode, class, image] 图像索引和 [episode, class] 类标。"""
        classes = []
        slots = []
        for selected in rng.integers(len(self.alphabet_classes), size=episodes):
            alphabet = self.alphabet_classes[selected]
            if len(alphabet) >= WAYS:
                classes.append(rng.choice(alphabet, WAYS, replace=False))
            else:
                other = rng.choice(self.other_classes[selected], WAYS - len(alphabet), replace=False)
                classes.append(np.concatenate((alphabet, other)))
            # 同一组共用书写槽位，首个槽位作支持图，其余槽位作不同笔迹的查询。
            drawer_count = self.pictures.shape[1]
            images_per_class = self.queries + 1
            shuffled_drawers = rng.permutation(drawer_count)
            drawers = shuffled_drawers[:images_per_class]
            slots.append(drawers)
        labels = np.stack(classes)
        drawer_slots = np.stack(slots)
        indices = self.pictures[labels[:, :, None], drawer_slots[:, None, :]]
        return indices, labels


def augment(images: torch.Tensor, strength: float, rotations: torch.Tensor, elastic: float = 0.0) -> torch.Tensor:
    """叠加各图独立的小仿射扰动、任务级直角旋转与可选弹性形变。"""
    count = len(images)
    noise = 2 * torch.rand((7, count), device=images.device) - 1
    angle = (0.32 * strength) * noise[0] + rotations
    sine = angle.sin()
    cosine = angle.cos()
    scale_x = 1 + (0.20 * strength) * noise[1]
    scale_y = 1 + (0.20 * strength) * noise[2]
    shear_x = (0.18 * strength) * noise[3]
    shear_y = (0.18 * strength) * noise[4]
    move_x = (0.13 * strength) * noise[5]
    move_y = (0.13 * strength) * noise[6]
    transforms = torch.stack((
        cosine * scale_x + sine * shear_y,
        -sine * scale_y + cosine * shear_x,
        move_x,
        sine * scale_x + cosine * shear_y,
        cosine * scale_y - sine * shear_x,
        move_y,
    ), dim=-1).reshape(count, 2, 3)
    grid = F.affine_grid(transforms, images.shape, align_corners=False)
    if elastic:
        # 将低分辨率随机位移插值为平滑位移场。
        controls = 2 * torch.rand((count, 2, 4, 4), device=images.device) - 1
        offsets = F.interpolate(controls, size=images.shape[-2:], mode="bicubic", align_corners=False)
        grid = grid + elastic * offsets.permute(0, 2, 3, 1)
    augmented_images = F.grid_sample(images, grid, align_corners=False)
    return augmented_images
