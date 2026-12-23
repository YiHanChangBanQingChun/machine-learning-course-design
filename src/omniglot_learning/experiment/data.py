"""图像归一化与同字母表情景训练。"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from omniglot_learning.common.data import ORIGINAL_IMAGE_SIZE, WAYS, Corpus, Split, load_data

IMAGE_SIZE = 40


def load_experiment_data(root: Path, image_size: int = IMAGE_SIZE) -> tuple[Corpus, Split, Split, Split]:
    """沿用任务 1 的划分和图像编号，按墨迹边界裁剪并居中。
    Args:
        root (Path): 数据根目录。
        image_size (int): 输出图像的边长。
    Returns:
        tuple[Corpus, Split, Split, Split]: 归一化的图像语料库、训练集、验证集和测试集。
    """
    corpus, train, validation, test = load_data(root, image_size=ORIGINAL_IMAGE_SIZE)
    image_count = len(corpus.relative_paths)
    pixels = np.zeros((image_count, 1, image_size, image_size), dtype=np.float32)
    grayscale_images = corpus.images[:, 0].numpy()
    for image_index, source in enumerate(grayscale_images):
        pixels[image_index, 0] = center_ink(source, image_size)
    image_tensor = torch.from_numpy(pixels)
    normalized_corpus = Corpus(image_tensor, corpus.relative_paths)
    return normalized_corpus, train, validation, test


def center_ink(source: np.ndarray, image_size: int) -> np.ndarray:
    """按墨迹边界裁剪、等比例缩放，再置于固定大小的黑底画布中央。

    输入是黑底亮笔画的 [H, W] 灰度图。阈值只用于定位墨迹边界，
    裁剪后仍保留框内的原始灰度细节。
    Args:
        source (np.ndarray): 黑底亮笔画的二维灰度数组。
        image_size (int): 输出画布的边长。
    Returns:
        np.ndarray: 形状为 (image_size, image_size) 的 float32 灰度图。
    """
    pixels = np.zeros((image_size, image_size), dtype=np.float32)
    rows, columns = np.nonzero(source >= 0.25)
    if not rows.size:
        return pixels
    ink_size = round(image_size * 0.85)
    ink_rows = slice(rows.min(), rows.max() + 1)
    ink_columns = slice(columns.min(), columns.max() + 1)
    crop = source[ink_rows, ink_columns]
    height, width = crop.shape
    scale = ink_size / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    scaled_crop = 255 * crop
    rounded_crop = scaled_crop.round()
    crop_uint8 = rounded_crop.astype(np.uint8)
    image = Image.fromarray(crop_uint8)
    resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    top = (image_size - resized_height) // 2
    left = (image_size - resized_width) // 2
    bottom = top + resized_height
    right = left + resized_width
    resized_pixels = np.asarray(resized) / 255.0
    pixels[top:bottom, left:right] = resized_pixels
    return pixels


class TrainEpisodes:
    """为每个选定类别采样一个支持样本和多个不同的查询样本。

    均匀采样字母表。对于字符数少于 20 的字母表，保留其中所有类别，
    并从其他训练类别中补足剩余名额。
    """

    def __init__(self, split: Split, queries: int) -> None:
        """索引训练字符、各字符的图像及可补入任务的其他字符。
        Args:
            split (Split): 训练划分。
            queries (int): 每个类别的查询样本数。
        """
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
        """生成 [episode, class, image] 图像索引和 [episode, class] 类标。
        Args:
            rng (np.random.Generator): 随机数生成器。
            episodes (int): 采样的任务数。
        Returns:
            tuple[np.ndarray, np.ndarray]: 图像索引和类标。
        """
        episode_classes = []
        episode_drawers = []
        drawer_count = self.pictures.shape[1]
        images_per_class = self.queries + 1
        for selected in rng.integers(len(self.alphabet_classes), size=episodes):
            alphabet_classes = self.alphabet_classes[selected]
            if len(alphabet_classes) >= WAYS:
                class_labels = rng.choice(alphabet_classes, WAYS, replace=False)
            else:
                missing_classes = WAYS - len(alphabet_classes)
                other = rng.choice(self.other_classes[selected], missing_classes, replace=False)
                class_labels = np.concatenate((alphabet_classes, other))
            episode_classes.append(class_labels)
            # 同一组共用书写槽位，首个槽位作为支持图，其余槽位作为不同笔迹的查询。
            shuffled_drawers = rng.permutation(drawer_count)
            drawers = shuffled_drawers[:images_per_class]
            episode_drawers.append(drawers)
        labels = np.stack(episode_classes)
        drawer_slots = np.stack(episode_drawers)
        indices = self.pictures[labels[:, :, None], drawer_slots[:, None, :]]
        return indices, labels


def augment(images: torch.Tensor, strength: float, rotations: torch.Tensor, elastic: float = 0.0) -> torch.Tensor:
    """叠加各图独立的小幅仿射扰动、任务级直角旋转与可选弹性形变。
    Args:
        images (torch.Tensor): [batch, channel, height, width] 图像。
        strength (float): 仿射扰动强度。
        rotations (torch.Tensor): [batch] 旋转角度，单位为弧度。
        elastic (float): 弹性形变强度。零表示不使用弹性形变。
    Returns:
        torch.Tensor: 扰动后的图像。
    """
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
    # 先组合旋转、缩放与错切，再将平移写入归一化坐标下的仿射矩阵。
    coefficient_xx = cosine * scale_x + sine * shear_y
    coefficient_xy = -sine * scale_y + cosine * shear_x
    coefficient_yx = sine * scale_x + cosine * shear_y
    coefficient_yy = cosine * scale_y - sine * shear_x
    coefficients = torch.stack(
        (coefficient_xx, coefficient_xy, move_x, coefficient_yx, coefficient_yy, move_y), dim=-1,
    )
    transforms = coefficients.reshape(count, 2, 3)
    grid = F.affine_grid(transforms, images.shape, align_corners=False)
    if elastic:
        # 将低分辨率随机位移插值为平滑位移场。
        controls = 2 * torch.rand((count, 2, 4, 4), device=images.device) - 1
        offsets = F.interpolate(controls, size=images.shape[-2:], mode="bicubic", align_corners=False)
        offsets = offsets.permute(0, 2, 3, 1)
        grid = grid + elastic * offsets
    augmented_images = F.grid_sample(images, grid, align_corners=False)
    return augmented_images
