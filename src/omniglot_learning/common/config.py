"""共享的图像对训练配置及项目预设路径。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    """图像对预算、验证早停和 SGD 优化参数。

    Args:
        train_pairs (int): 训练集图像对数量。
        validation_pairs (int): 验证集图像对数量。
        test_pairs (int): 测试集图像对数量。
        affine_copies (int): 每个基础训练图像对的仿射增强副本数。
        batch_size (int): 每轮训练的图像对批大小。
        max_epochs (int): 最大训练轮数。
        patience (int): 验证 one-shot 准确率未提高时的早停耐心轮数。
        learning_rate (float): 初始学习率。
        learning_rate_decay (float): 每轮训练后衰减学习率的系数。
        initial_momentum (float): SGD 的初始动量。
        maximum_momentum (float): SGD 的最大动量。
        momentum_ramp_epochs (int): 动量从初始值升温到最大值所需的轮数。
        weight_decay (float): L2 正则化系数。
        num_workers (int): 用于加载数据的 CPU 进程数量，0 表示主进程加载数据。
    """

    train_pairs: int = 30000
    validation_pairs: int = 10000
    test_pairs: int = 10000
    affine_copies: int = 0
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 20
    learning_rate: float = 0.01
    learning_rate_decay: float = 0.99
    initial_momentum: float = 0.5
    maximum_momentum: float = 0.9
    momentum_ramp_epochs: int = 20
    weight_decay: float = 0.0001
    num_workers: int = 0

    def validate(self) -> None:
        """在加载数据前检查配对、训练预算和优化设置。

        Raises:
            ValueError: 训练对数量、轮数、优化参数或加载设置超出允许范围。
        """
        for pair_count in (self.train_pairs, self.validation_pairs, self.test_pairs):
            if pair_count < 2 or pair_count % 2:
                raise ValueError("图像对数量必须是大于或等于 2 的偶数")
        if min(self.batch_size, self.max_epochs, self.patience, self.momentum_ramp_epochs) < 1:
            raise ValueError("批大小、轮数、早停耐心和动量升温轮数需要大于 0")
        if min(self.affine_copies, self.num_workers, self.weight_decay) < 0:
            raise ValueError("增强副本数、工作进程数量和权重衰减需要为非负值")
        if self.learning_rate <= 0 or not 0 < self.learning_rate_decay <= 1:
            raise ValueError("学习率需要大于 0，学习率衰减系数需要在 (0, 1] 中")
        if not 0 <= self.initial_momentum <= self.maximum_momentum < 1:
            raise ValueError("动量需要从 [0, 1) 内的初始值递增到上限")


LEGACY_PRESETS = {
    "task1.toml": "configs/task1/course.toml",
    "task1_affine.toml": "configs/task1/experiments/affine.toml",
    "task1_baseline.toml": "configs/task1/experiments/baseline.toml",
    "task1_paper.toml": "configs/task1/paper.toml",
    "task1_paper_30k_affine2.toml": "configs/task1/experiments/paper_30k_affine2.toml",
    "task1_reference.toml": "configs/task1/experiments/reference.toml",
    "task1_spatial.toml": "configs/task1/experiments/spatial.toml",
    "task2.toml": "configs/task2/course.toml",
    "task2_paper.toml": "configs/task2/paper.toml",
    "task3.toml": "configs/task3/course.toml",
    "task3_paper.toml": "configs/task3/paper.toml",
}


def resolve_config_path(path: Path, project_root: Path) -> Path:
    """在项目 configs 目录下兼容旧预设名，优先使用调用者指定的现有文件。
    Args:
        path (Path): 命令行指定的配置路径或旧预设文件名。
        project_root (Path): 项目根目录，用于解析 configs 下的预设。
    Returns:
        Path: 实际使用的配置文件路径。
    """
    if path.exists() or path.parent.resolve() != (project_root / "configs").resolve():
        return path
    relative_path = LEGACY_PRESETS.get(path.name)
    if relative_path is None:
        return path
    migrated = project_root / relative_path
    return migrated
