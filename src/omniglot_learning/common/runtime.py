"""提供可供 Omniglot 各任务复用的设备、加载、调度与记录工具。"""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
from typing import Protocol

import torch
from torch.utils.data import DataLoader, Dataset

from .data import Corpus, Split


class BatchSettings(Protocol):
    """构造 DataLoader 所需的批大小和工作进程设置。"""

    @property
    def batch_size(self) -> int:
        """每个小批次读取的样本数。"""
        ...

    @property
    def num_workers(self) -> int:
        """并行读取样本的工作进程数。"""
        ...


class SGDScheduleSettings(Protocol):
    """按轮计算 SGD 学习率和动量所需的设置。"""

    @property
    def learning_rate(self) -> float:
        """初始 SGD 学习率。"""
        ...

    @property
    def learning_rate_decay(self) -> float:
        """每轮应用的学习率乘数。"""
        ...

    @property
    def initial_momentum(self) -> float:
        """首轮采用的 SGD 动量。"""
        ...

    @property
    def maximum_momentum(self) -> float:
        """爬升结束后维持的动量上限。"""
        ...

    @property
    def momentum_ramp_epochs(self) -> int:
        """动量升至上限所需的轮次。"""
        ...


def write_json(path: Path, values: dict) -> None:
    """写入 UTF-8 JSON，再用同目录临时文件替换目标文件。

    Args:
        path (Path): 输出文件路径，父目录须已存在。
        values (dict): 可序列化为 JSON 的结果。
    """
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def select_device(requested: str) -> torch.device:
    """检查运行设备，并在自动模式下按 CUDA、MPS、CPU 的顺序选择。

    Args:
        requested (str): auto、cuda、mps 或 cpu。

    Returns:
        torch.device: 最终用于运行实验的 PyTorch 设备。

    Raises:
        RuntimeError: 明确请求的加速设备不可用。
    """
    if requested == "auto":
        requested = "cpu"
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 PyTorch 构建或选择 CPU")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用，请从本机终端运行或选择 CPU")
    device = torch.device(requested)
    return device


def describe_data(corpus: Corpus, splits: tuple[Split, ...]) -> dict:
    """统计各划分，并按图像路径和像素生成数据指纹。

    Args:
        corpus (Corpus): 包含图像和相对路径的图像库。
        splits (tuple[Split, ...]): 要纳入统计的划分序列。

    Returns:
        dict: 包含输入形状、SHA-256 指纹及各划分的样本统计。
    """
    identifiers = "\n".join(corpus.relative_paths).encode("utf-8")
    digest = sha256(identifiers)
    digest.update(memoryview(corpus.images.numpy()))
    image_shape = list(corpus.images.shape[1:])
    values = {"image_shape": image_shape, "sha256": digest.hexdigest(), "splits": {}}
    for split in splits:
        class_count = 0
        image_count = 0
        pixel_slots = {}
        for alphabet, characters in split.alphabets.items():
            class_count += len(characters)
            alphabet_slots = list(split.drawers_by_alphabet[alphabet])
            image_count += len(characters) * len(alphabet_slots)
            pixel_slots[alphabet] = alphabet_slots
        values["splits"][split.name] = {
            "alphabet_count": len(split.alphabets),
            "character_count": class_count,
            "image_count": image_count,
            "drawer_slots_by_alphabet": pixel_slots,
        }
    return values


def make_loader(
    dataset: Dataset | range, settings: BatchSettings, seed: int, shuffle: bool,
) -> DataLoader:
    """使用独立、固定种子的生成器构造批次加载器。

    Args:
        dataset (Dataset | range): 提供样本的数据集，或由训练端批量取样时使用的索引范围。
        settings (BatchSettings): 提供批大小和加载工作进程数的配置。
        seed (int): 当前加载器的随机种子。
        shuffle (bool): 是否打乱数据集的访问顺序。

    Returns:
        DataLoader: 按数据集的样本格式组成批次的加载器。
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=shuffle,
        num_workers=settings.num_workers,
        generator=generator,
    )
    return loader


def set_schedule(optimizer: torch.optim.SGD, settings: SGDScheduleSettings, epoch: int) -> tuple[float, float]:
    """按轮设置学习率和动量，优先采用每个参数组的配置。

    任务 1 的论文动量模式在学习率变化时换算 SGD 缓冲区，使动量作用于上一步参数更新量。

    Args:
        optimizer (torch.optim.SGD): 将在原地更新参数组的优化器。
        settings (SGDScheduleSettings): 全局初值、衰减倍率及动量递增设置。
        epoch (int): 当前训练轮次，从 1 开始。

    Returns:
        tuple[float, float]: 以全局配置计算的本轮学习率和动量，用于逐轮日志。
    """
    completed_epochs = epoch - 1
    decay = settings.learning_rate_decay ** completed_epochs
    learning_rate = settings.learning_rate * decay
    progress = min(completed_epochs / settings.momentum_ramp_epochs, 1.0)
    momentum_range = settings.maximum_momentum - settings.initial_momentum
    momentum = settings.initial_momentum + progress * momentum_range
    for group in optimizer.param_groups:
        initial_lr = group.get("initial_lr", settings.learning_rate)
        maximum_momentum = group.get("maximum_momentum", settings.maximum_momentum)
        previous_lr = group["lr"]
        next_lr = initial_lr * decay
        if group.get("paper_velocity") and next_lr != previous_lr:
            # SGD 保存的是梯度缓冲区。换算后，-next_lr × buffer 仍等于上一步更新量。
            scale = previous_lr / next_lr
            for parameter in group["params"]:
                parameter_state = optimizer.state.get(parameter, {})
                buffer = parameter_state.get("momentum_buffer")
                if buffer is not None:
                    buffer.mul_(scale)
        group["lr"] = next_lr
        group_momentum_range = maximum_momentum - settings.initial_momentum
        group["momentum"] = settings.initial_momentum + progress * group_momentum_range
    return learning_rate, momentum


def write_history(path: Path, history: list[dict]) -> None:
    """把检查点中的逐轮历史写成 CSV，并替换目标文件。

    Args:
        path (Path): 输出 CSV 路径，父目录须已存在。
        history (list[dict]): 非空的逐轮指标列表。最近一轮的键决定列顺序。
    """
    temporary_path = path.with_suffix(".csv.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[-1]))
        writer.writeheader()
        writer.writerows(history)
    temporary_path.replace(path)


def make_cuda_grad_scaler() -> torch.amp.GradScaler | torch.cuda.amp.GradScaler:
    """创建 CUDA FP16 训练的梯度缩放器。

    Returns:
        GradScaler: 所安装的 PyTorch 版本提供的 CUDA 梯度缩放器。
    """
    # PyTorch 2.2 使用 CUDA 命名空间，较新的版本提供统一的 GradScaler。
    scaler_type = getattr(torch.amp, "GradScaler", None)
    if scaler_type is None:
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = scaler_type("cuda")
    return scaler
