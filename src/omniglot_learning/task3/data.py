"""按 Omniglot 划分采样三元组，供任务 3 训练与验证使用。"""

from dataclasses import dataclass
import random

import torch
from torch.utils.data import Dataset

from ..common.augmentation import distort_image
from ..common.data import Corpus, Split


@dataclass(frozen=True)
class TripletRecord:
    """按锚点、同类正样本、异类负样本的顺序记录三个图像索引。"""

    anchor_index: int
    positive_index: int
    negative_index: int


def sample_triplets(split: Split, count: int, seed: int) -> list[TripletRecord]:
    """在指定划分内按字母表均衡采样，可按种子复现。

    锚点和正样本是同类的两张不同图像。负样本从同一字母表的另一个字符中
    选取，并使用与正样本相同的书写编号，使两个距离对应相同的书写编号组合。

    Args:
        split (Split): 提供可选字符、书写编号和图像索引的划分。
        count (int): 需要采样的基础三元组数量。
        seed (int): 采样及打乱顺序使用的随机种子。

    Returns:
        list[TripletRecord]: 已打乱的索引列表，允许不同记录选中同一个三元组。
    """
    if count < 1:
        raise ValueError("三元组数量必须大于 0")
    rng = random.Random(seed)
    alphabet_names = sorted(split.alphabets)
    rng.shuffle(alphabet_names)
    class_names_by_alphabet = {}
    for alphabet in alphabet_names:
        class_names_by_alphabet[alphabet] = sorted(split.alphabets[alphabet])

    triplets = []
    for index in range(count):
        alphabet = alphabet_names[index % len(alphabet_names)]
        character_index = split.alphabets[alphabet]
        class_names = class_names_by_alphabet[alphabet]
        anchor_class, negative_class = rng.sample(class_names, 2)
        drawers = split.drawers_by_alphabet[alphabet]
        anchor_drawer, candidate_drawer = rng.sample(drawers, 2)
        record = TripletRecord(
            anchor_index=character_index[anchor_class][anchor_drawer],
            positive_index=character_index[anchor_class][candidate_drawer],
            negative_index=character_index[negative_class][candidate_drawer],
        )
        triplets.append(record)
    rng.shuffle(triplets)
    return triplets


class TripletDataset(Dataset):
    """按索引提供一组三元组和可选的训练集仿射副本。"""

    def __init__(
        self,
        corpus: Corpus,
        split: Split,
        count: int,
        seed: int,
        affine_copies: int = 0,
        *,
        triplet_records: list[TripletRecord] | None = None,
    ) -> None:
        """接收本轮已选好的三元组，或按原有方式随机生成。仿射副本按索引复现。

        Args:
            corpus (Corpus): 按实验分辨率预处理的图像库。
            split (Split): 唯一允许取样的图像范围。
            count (int): 基础三元组数量。
            seed (int): 索引采样和仿射变换的随机种子。
            affine_copies (int): 每个基础三元组附加的增强副本数。
            triplet_records (list[TripletRecord] | None): 在当前划分内预先选好的基础三元组。

        Raises:
            ValueError: 基础记录数无效，或对当前划分指定了无效的仿射副本数。
        """
        if affine_copies < 0 or (affine_copies and split.name != "train"):
            raise ValueError("仿射副本数量不能为负，且只能增强训练三元组")
        if triplet_records is None:
            triplet_records = sample_triplets(split, count, seed)
        elif count < 1 or len(triplet_records) != count:
            raise ValueError("提供的记录数必须与非零的基础三元组数量一致")
        self.corpus = corpus
        self.triplet_records = triplet_records
        self.seed = seed
        self.affine_copies = affine_copies

    def image_groups(self) -> list[tuple[int, int, int]]:
        """按基础记录原顺序返回锚图、正例和负例索引，供批量加载复用。
        Returns:
            list[tuple[int, int, int]]: 每条记录的三张图像索引。
        """
        groups = []
        for triplet in self.triplet_records:
            groups.append((triplet.anchor_index, triplet.positive_index, triplet.negative_index))
        return groups

    def __len__(self) -> int:
        """统计原始三元组和仿射副本的总量。

        Returns:
            int: 基础三元组数乘以原始数据与仿射副本的总份数。
        """
        count = len(self.triplet_records) * (1 + self.affine_copies)
        return count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按锚点、正样本、负样本的顺序返回三张 (1, H, W) 图像。

        Args:
            index (int): 含增强副本的数据集索引。支持 Python 负索引。

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 按锚点、正样本、负样本排列的图像张量，每张形状为 (1, H, W)。

        Raises:
            IndexError: 索引超出数据集范围。
        """
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("三元组索引超出范围")
        base_count = len(self.triplet_records)
        base_index = index % base_count
        record = self.triplet_records[base_index]
        x_a = self.corpus.images[record.anchor_index]
        x_p = self.corpus.images[record.positive_index]
        x_n = self.corpus.images[record.negative_index]
        if index >= base_count:
            # 同一个副本索引始终生成同一组变换，三个分支独立取样。
            base_seed = self.seed + index * 3
            x_a = distort_image(x_a, random.Random(base_seed))
            x_p = distort_image(x_p, random.Random(base_seed + 1))
            x_n = distort_image(x_n, random.Random(base_seed + 2))
        return x_a, x_p, x_n
