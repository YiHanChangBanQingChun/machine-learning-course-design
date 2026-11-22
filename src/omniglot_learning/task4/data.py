"""为普通分类器构造图像与类别编号，支持讲义的两种数据划分。"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..common.data import (
    IMAGE_SIZE,
    ORIGINAL_IMAGE_SIZE,
    TRAIN_DRAWERS,
    VALIDATION_DRAWERS,
    Corpus,
    Split,
    _alphabet_paths,
    _append_split,
    load_data,
    read_image,
)


CLOSED_SET_TEST_DRAWERS = tuple(range(17, 21))
OMNIGLOT_CLASS_COUNT = 1623


def load_classification_data(root: Path, image_size: int, protocol: str) -> tuple[Corpus, Split, Split, Split]:
    """加载单样本划分或覆盖所有字符的 12／4／4 闭集划分。

    Args:
        root (Path): Omniglot 根目录或其上一级数据目录。
        image_size (int): 课程版或论文版的目标图像边长。
        protocol (str): one-shot 沿用任务 1–3 划分，closed-set 按类别内部划分。

    Returns:
        tuple[Corpus, Split, Split, Split]: 共享图像库以及按训练、验证、测试顺序排列的三个划分。

    Raises:
        ValueError: 划分协议、输入尺寸或数据内容不符合要求。
    """
    if protocol == "one-shot":
        corpus, train, validation, test = load_data(root, image_size)
        return corpus, train, validation, test
    if protocol != "closed-set":
        raise ValueError(f"未知的任务 4 评测方式：{protocol}")
    if image_size not in (IMAGE_SIZE, ORIGINAL_IMAGE_SIZE):
        raise ValueError(f"仅支持 {IMAGE_SIZE}×{IMAGE_SIZE} 或 {ORIGINAL_IMAGE_SIZE}×{ORIGINAL_IMAGE_SIZE}")

    data_directory = Path(root)
    if data_directory.name != "omniglot-py":
        data_directory = data_directory / "omniglot-py"
    background_alphabets = _alphabet_paths(data_directory / "images_background", 30)
    evaluation_alphabets = _alphabet_paths(data_directory / "images_evaluation", 20)
    if set(background_alphabets) & set(evaluation_alphabets):
        raise ValueError("两个原始图像划分的字母表存在重叠")
    alphabet_paths = background_alphabets.copy()
    alphabet_paths.update(evaluation_alphabets)

    # 每个字符的书写编号只进入一个划分。三个划分共享字符集合与类别编号。
    relative_paths = []
    train_drawers = dict.fromkeys(alphabet_paths, TRAIN_DRAWERS)
    validation_drawers = dict.fromkeys(alphabet_paths, VALIDATION_DRAWERS)
    test_drawers = dict.fromkeys(alphabet_paths, CLOSED_SET_TEST_DRAWERS)
    train = _append_split("train", alphabet_paths, train_drawers, data_directory, relative_paths)
    validation = _append_split("validation", alphabet_paths, validation_drawers, data_directory, relative_paths)
    test = _append_split("test", alphabet_paths, test_drawers, data_directory, relative_paths)
    class_count = len(build_class_names(train))
    if class_count != OMNIGLOT_CLASS_COUNT:
        raise ValueError(f"Omniglot 应包含 {OMNIGLOT_CLASS_COUNT} 个字符类别，实际 {class_count}")

    # 逐图写入唯一的像素缓冲区，105×105 时也只保留一份完整数组。
    pixels = np.empty((len(relative_paths), image_size, image_size), dtype=np.float32)
    for index, relative_path in enumerate(relative_paths):
        pixels[index] = read_image(data_directory / relative_path, image_size)
    images = torch.from_numpy(pixels).unsqueeze(1)
    corpus = Corpus(images, tuple(relative_paths))
    return corpus, train, validation, test


def build_class_names(split: Split) -> tuple[str, ...]:
    """按字母表和字符目录排序，得到分类头各输出位置的类别名称。

    Args:
        split (Split): 用来定义分类头类别的训练划分。

    Returns:
        tuple[str, ...]: 按类别编号排列的字母表／字符目录组合。
    """
    class_names = []
    for alphabet in sorted(split.alphabets):
        for character in sorted(split.alphabets[alphabet]):
            # 不同字母表可以有同名的字符目录，类别名称须包含字母表。
            class_name = f"{alphabet}/{character}"
            class_names.append(class_name)
    return tuple(class_names)


class ClassificationDataset(Dataset):
    """按稳定顺序提供图像与对应的整数类别编号。"""

    def __init__(self, corpus: Corpus, split: Split, class_names: tuple[str, ...]) -> None:
        """用训练划分确定的类别顺序映射样本，闭集评估沿用同一顺序。

        Args:
            corpus (Corpus): 保存像素张量和原始路径的共享图像库。
            split (Split): 本数据集允许读取的图像索引。
            class_names (tuple[str, ...]): 分类头对应的类别名称，位置即类别编号。
        """
        class_ids = {}
        for class_id, class_name in enumerate(class_names):
            class_ids[class_name] = class_id

        image_indices = []
        labels = []
        for alphabet in sorted(split.alphabets):
            characters = split.alphabets[alphabet]
            for character in sorted(characters):
                class_name = f"{alphabet}/{character}"
                if class_name not in class_ids:
                    raise ValueError(f"分类头未包含字符类别：{class_name}")
                class_id = class_ids[class_name]
                images_by_drawer = characters[character]
                for drawer in sorted(images_by_drawer):
                    image_indices.append(images_by_drawer[drawer])
                    labels.append(class_id)

        self.corpus = corpus
        self.image_indices = tuple(image_indices)
        self._labels = tuple(labels)

    def __len__(self) -> int:
        """返回当前划分中可供分类的图像数。

        Returns:
            int: 划分中登记的图像数。
        """
        return len(self.image_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """按位置读取图像及整数标签，图像形状为 (1, H, W)。

        Args:
            index (int): 数据集内的位置，由内部索引表映射到图像库。

        Returns:
            tuple[torch.Tensor, int]: 灰度图像张量和训练类别表中的整数标签。
        """
        image_index = self.image_indices[index]
        image = self.corpus.images[image_index]
        label = self._labels[index]
        return image, label
