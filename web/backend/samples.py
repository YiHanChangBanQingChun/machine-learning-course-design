"""按课程协议选择可追溯的真图，并逐张复用原项目预处理。"""

import random
from pathlib import Path

import numpy as np
import torch

from omniglot_learning.common.data import (
    TRAIN_DRAWERS,
    _alphabet_paths,
    _append_split,
    _official_runs,
    read_image,
)
from omniglot_learning.experiment.data import TrainEpisodes, center_ink
from omniglot_learning.task4.data import CLOSED_SET_TEST_DRAWERS


class Samples:
    """只为随机挑中的图像读入像素，避免常驻整套 Omniglot 张量。"""

    def __init__(self, root: Path) -> None:
        """索引公开数据分组、训练书写编号和作者固定 20 轮。"""
        self.root = root
        background = _alphabet_paths(root / "images_background", 30)
        evaluation = _alphabet_paths(root / "images_evaluation", 20)
        all_alphabets = {**background, **evaluation}
        self.paths: list[str] = []
        self.train = _append_split(
            "train", background, dict.fromkeys(background, TRAIN_DRAWERS), root, self.paths,
        )
        self.closed_train = _append_split(
            "train", all_alphabets, dict.fromkeys(all_alphabets, TRAIN_DRAWERS), root, self.paths,
        )
        self.closed_test = _append_split(
            "test", all_alphabets, dict.fromkeys(all_alphabets, CLOSED_SET_TEST_DRAWERS), root, self.paths,
        )
        self.runs = _official_runs()
        self.alphabets = sorted(all_alphabets)
        self.image_paths = set(self.paths)
        for run in self.runs:
            self.image_paths.update(run["query_paths"])
            self.image_paths.update(run["support_paths"])

    def choose(self, protocol: str, rng: random.Random, alphabet: str | None) -> dict:
        """抽取固定题库的一道题，或者抽取闭集测试的一张留出图。"""
        if protocol == "closed-set":
            if not alphabet:
                alphabet = rng.choice(self.alphabets)
            image = self.sample_class(self.closed_test, rng, alphabet)
            return {"query": image, "supports": [], "target": None, "run": None}
        candidates = [run for run in self.runs if not alphabet or run["alphabet"] == alphabet]
        run = rng.choice(candidates)
        question = rng.randrange(len(run["query_paths"]))
        return {
            "query": run["query_paths"][question],
            "supports": run["support_paths"],
            "target": run["target_indices"][question],
            "run": run["run"],
        }

    def sample_class(self, split, rng: random.Random, alphabet: str | None = None) -> str:
        """从指定划分抽一张图像，供闭集预测或分类损失计算。"""
        if not alphabet:
            alphabet = rng.choice(sorted(split.alphabets))
        characters = split.alphabets[alphabet]
        character = rng.choice(sorted(characters))
        slot = rng.choice(split.drawers_by_alphabet[alphabet])
        return self.paths[characters[character][slot]]

    def training_episode(self, query_count: int, seed: int):
        """复用同字母表扩展的训练采样器，保留样本排列和辅助类别号。"""
        sampler = TrainEpisodes(self.train, query_count)
        indices, labels = sampler.sample(np.random.default_rng(seed), 1)
        paths = [self.paths[index] for index in indices.reshape(-1)]
        return paths, labels, sampler.class_count

    def batch(self, paths: list[str], image_size: int, spatial: bool = False) -> torch.Tensor:
        """逐图生成 [B, 1, H, W]，扩展模型沿用墨迹裁剪与居中。"""
        pixels = []
        for relative in paths:
            image_path = self.root / relative
            if spatial:
                native = read_image(image_path, 105)
                image = center_ink(native, image_size)
            else:
                image = read_image(image_path, image_size)
            pixels.append(image)
        return torch.from_numpy(np.stack(pixels)).unsqueeze(1)


def image_details(path: str) -> dict:
    """将已登记的样本路径转换为浏览器标签。"""
    relative = Path(path)
    alphabet = relative.parent.parent.name
    character = relative.parent.name
    return {
        "path": path,
        "alphabet": alphabet,
        "character": character,
        "className": f"{alphabet}/{character}",
        "drawer": relative.stem.rsplit("_", 1)[-1],
    }
