"""为任务 1、2 采样同类和异类图像对。"""

from dataclasses import dataclass
import random

import torch
from torch.utils.data import Dataset

from .augmentation import distort_image
from .data import Corpus, Split


@dataclass(frozen=True)
class PairRecord:
    """保存一个图像对在图像库中的位置和真实标签。

    Attributes:
        image_index_1 (int): 第一张图在图像库中的索引。
        image_index_2 (int): 第二张图在图像库中的索引。
        label (int): 1 表示同一字符，0 表示不同字符。
    """

    image_index_1: int
    image_index_2: int
    label: int


def _sample_pairs(
    split: Split, count: int, seed: int, *, cross_drawer_negatives: bool = False,
) -> list[PairRecord]:
    """在一个划分内按字母表均衡采样正对和负对。

    Args:
        split (Split): 提供图像索引的训练、验证或测试划分。
        count (int): 基础图像对数，须为大于或等于 2 的偶数。
        seed (int): 字母表排序、图像采样和结果打乱使用的随机种子。
        cross_drawer_negatives (bool): 训练负对的两张图是否必须跨书写编号。

    Returns:
        list[PairRecord]: 已打乱且正负各半的配对记录，允许不同记录选中同一对图像。
    """
    rng = random.Random(seed)
    replacement_rng = None
    if cross_drawer_negatives:
        # 另一条随机流专用于换图，原采样流中的字符、正对和打乱顺序保持一致。
        replacement_rng = random.Random(f"cross_drawer_negatives:{seed}")
    alphabet_names = sorted(split.alphabets)
    class_names_by_alphabet = {}
    for alphabet, characters in split.alphabets.items():
        class_names_by_alphabet[alphabet] = sorted(characters)
    pair_records = []
    label_count = count // 2
    for label in (0, 1):
        balanced_alphabets = alphabet_names.copy()
        rng.shuffle(balanced_alphabets)
        for index in range(label_count):
            alphabet = balanced_alphabets[index % len(balanced_alphabets)]
            class_names = class_names_by_alphabet[alphabet]
            draw_indices = split.alphabets[alphabet]
            drawers = split.drawers_by_alphabet[alphabet]
            if label == 1:
                class_name = rng.choice(class_names)
                drawer_1, drawer_2 = rng.sample(drawers, 2)
                image_index_1 = draw_indices[class_name][drawer_1]
                image_index_2 = draw_indices[class_name][drawer_2]
            else:
                class_name_1, class_name_2 = rng.sample(class_names, 2)
                drawer_1 = rng.choice(drawers)
                drawer_2 = rng.choice(drawers)
                if replacement_rng is not None and drawer_1 == drawer_2:
                    alternative_drawers = [drawer for drawer in drawers if drawer != drawer_1]
                    drawer_2 = replacement_rng.choice(alternative_drawers)
                image_index_1 = draw_indices[class_name_1][drawer_1]
                image_index_2 = draw_indices[class_name_2][drawer_2]
            pair_record = PairRecord(image_index_1, image_index_2, label)
            pair_records.append(pair_record)
    rng.shuffle(pair_records)
    return pair_records


def _sample_matched_pairs(split: Split, count: int, seed: int) -> list[PairRecord]:
    """按 Koch 学位论文附录 A.2 从三张图生成一个正对和一个负对。

    Args:
        split (Split): 提供各字母表的字符与可用书写编号。
        count (int): 正负配对的总数，须为大于或等于 2 的偶数。
        seed (int): 字母表余数分配、字符和编号抽样、配对打乱的种子。

    Returns:
        list[PairRecord]: 已打乱的配对。每个正负对组合共享第一张图和第二张图的书写编号。
    """
    rng = random.Random(seed)
    alphabet_names = sorted(split.alphabets)
    rng.shuffle(alphabet_names)
    pair_groups_per_alphabet, extra_groups = divmod(count // 2, len(alphabet_names))
    pair_records = []
    for index, alphabet in enumerate(alphabet_names):
        group_count = pair_groups_per_alphabet
        if index < extra_groups:
            group_count += 1
        characters = split.alphabets[alphabet]
        class_names = sorted(characters)
        drawers = split.drawers_by_alphabet[alphabet]
        for _ in range(group_count):
            anchor_class, other_class = rng.sample(class_names, 2)
            drawer_1, drawer_2 = rng.sample(drawers, 2)
            anchor_index = characters[anchor_class][drawer_1]
            positive_index = characters[anchor_class][drawer_2]
            negative_index = characters[other_class][drawer_2]
            pair_records.append(PairRecord(anchor_index, positive_index, 1))
            pair_records.append(PairRecord(anchor_index, negative_index, 0))
    rng.shuffle(pair_records)
    return pair_records


class PairDataset(Dataset):
    """提供固定的同类和异类图像对，并按索引生成可复现的仿射副本。"""

    def __init__(
        self, corpus: Corpus, split: Split, count: int, seed: int, affine_copies: int = 0,
        *, cross_drawer_negatives: bool = False, matched_pairs: bool = False,
        pair_records: list[PairRecord] | None = None,
    ) -> None:
        """生成原始图像对的索引，并为配置的副本保留索引。

        Args:
            corpus (Corpus): 按实验分辨率预处理的图像库。
            split (Split): 允许取样的图像范围。
            count (int): 基础图像对数，正例和负例各占一半。
            seed (int): 配对和数据增强的随机种子。
            affine_copies (int): 每个基础图像对附加的仿射副本数。
            cross_drawer_negatives (bool): 训练负对的两张图是否必须跨书写编号。
            matched_pairs (bool): 是否用 Koch 的共享锚图方案同时构造正负对。
            pair_records (list[PairRecord] | None): 预先选好的基础配对；提供时跳过随机采样。

        Raises:
            ValueError: 配对数、副本数或采样选项的组合无效。
        """
        if count < 2 or count % 2 != 0:
            raise ValueError("图像对数必须为正偶数")
        if affine_copies < 0 or (affine_copies and split.name != "train"):
            raise ValueError("仿射副本数量不能为负，且只能增强训练图像对")
        if cross_drawer_negatives and split.name != "train":
            raise ValueError("跨书写编号负对只能用于训练集")
        if cross_drawer_negatives and matched_pairs:
            raise ValueError("共享锚图采样已让正负对都跨书写编号")
        if pair_records is not None and (cross_drawer_negatives or matched_pairs):
            raise ValueError("已提供 pair_records 时不能再指定采样选项")
        self.corpus = corpus
        if pair_records is not None:
            if len(pair_records) != count:
                raise ValueError("提供的记录数必须与基础图像对数量一致")
            self.pair_records = list(pair_records)
        elif matched_pairs:
            self.pair_records = _sample_matched_pairs(split, count, seed)
        else:
            self.pair_records = _sample_pairs(split, count, seed, cross_drawer_negatives=cross_drawer_negatives)
        self.seed = seed
        self.affine_copies = affine_copies
        labels = []
        for pair_record in self.pair_records:
            labels.append(pair_record.label)
        base_labels = torch.tensor(labels, dtype=torch.float32)
        self.labels = base_labels.repeat(1 + affine_copies)

    def __len__(self) -> int:
        """统计数据集中的原始图像对和增强副本。

        Returns:
            int: 基础图像对数 ×（1 + 每对的仿射副本数）。
        """
        pair_count = len(self.labels)
        return pair_count

    def affine_seeds(self, index: int) -> tuple[int, int]:
        """由有效图像对索引派生两张图各自的仿射种子，两张图独立采样。
        Args:
            index (int): 包含仿射副本在内的有效图像对索引。
        Returns:
            tuple[int, int]: 第一张图和第二张图各自的仿射种子。
        """
        seed_1 = self.seed + index * 2
        seed_2 = seed_1 + 1
        return seed_1, seed_2

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按索引读取图像对，若索引指向增强副本则分别变换两张图。

        Args:
            index (int): 图像对的索引，原始图像对排在增强副本之前。支持负索引。

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 两张形状为 (1, H, W) 的图像与
                float32 标量标签。H 和 W 由配置确定，标签 1 表示同类，0 表示异类。

        Raises:
            IndexError: 索引超出数据集范围。
        """
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("图像对索引超出范围")
        base_count = len(self.pair_records)
        base_index = index % base_count
        pair_record = self.pair_records[base_index]
        x1 = self.corpus.images[pair_record.image_index_1]
        x2 = self.corpus.images[pair_record.image_index_2]
        if index >= base_count:
            seed_1, seed_2 = self.affine_seeds(index)
            x1 = distort_image(x1, random.Random(seed_1))
            x2 = distort_image(x2, random.Random(seed_2))
        y = self.labels[index]
        return x1, x2, y
