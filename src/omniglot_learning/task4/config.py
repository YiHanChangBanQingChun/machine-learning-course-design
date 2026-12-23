"""任务 4 的数据划分、分类网络与 SGD 训练配置。"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
import tomllib
from typing import ClassVar

from ..common.backbone import ARCHITECTURE_IMAGE_SIZES
from ..common.config import resolve_config_path


PROTOCOLS = ("one-shot", "closed-set")


@dataclass(frozen=True)
class ClassificationTrainingConfig:
    """保存批次大小、早停预算和 SGD 优化设置。

    Attributes:
        batch_size (int): 每个训练批次的图像数。
        max_epochs (int): 总轮次上限。
        patience (int): 验证正确数连续未提高的早停轮数。
        learning_rate (float): SGD 初始学习率。
        learning_rate_decay (float): 每轮学习率乘数。
        initial_momentum (float): 动量线性升温的起始值。
        maximum_momentum (float): 动量线性升温的上限。
        momentum_ramp_epochs (int): 动量从起始值升至上限所用的轮数。
        weight_decay (float): SGD 的权重衰减系数。
        num_workers (int): DataLoader 工作进程数。0 表示在主进程读取样本。
    """

    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 20
    learning_rate: float = 0.05
    learning_rate_decay: float = 0.99
    initial_momentum: float = 0.5
    maximum_momentum: float = 0.9
    momentum_ramp_epochs: int = 20
    weight_decay: float = 0.0001
    num_workers: int = 0

    def validate(self) -> None:
        """在读取图像前核对批次、轮次和优化参数。

        Raises:
            ValueError: 批次、轮次、动量或其他 SGD 参数超出有效范围。
        """
        positive_integers = (
            self.batch_size, self.max_epochs, self.patience, self.momentum_ramp_epochs,
        )
        for value in positive_integers:
            if type(value) is not int or value < 1:
                raise ValueError("批大小、轮数、耐心和动量升温轮数需要是正整数")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("数据加载进程数需要是非负整数")

        numerical_settings = {
            "learning_rate": self.learning_rate,
            "learning_rate_decay": self.learning_rate_decay,
            "initial_momentum": self.initial_momentum,
            "maximum_momentum": self.maximum_momentum,
            "weight_decay": self.weight_decay,
        }
        for name, value in numerical_settings.items():
            if type(value) not in {int, float} or not isfinite(value):
                raise ValueError(f"{name} 需要是有限数值")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate 需要是正数")
        if not 0 < self.learning_rate_decay <= 1:
            raise ValueError("learning_rate_decay 需要在 (0, 1] 内")
        if not 0 <= self.initial_momentum <= self.maximum_momentum < 1:
            raise ValueError("动量需要从 [0, 1) 内的初始值递增到上限")
        if self.weight_decay < 0:
            raise ValueError("weight_decay 需要是非负数")


@dataclass(frozen=True)
class ClassificationConfig:
    """保存数据根目录、两种评测方式及分类网络的实验设置。

    Attributes:
        supported_architectures (tuple[str, ...]): 允许从 TOML 选择的编码器布局。
        data_dir (Path): Omniglot 数据目录。
        run_dir (Path): 存放训练状态和评估归档的运行目录。
        seed (int): 模型初始化、训练图像顺序及单样本验证查询的基础种子。
        device (str): 训练和评估设备，auto 表示自动选择。
        threads (int): PyTorch CPU 算子的线程数。
        protocol (str): one-shot 使用特征最近邻，closed-set 使用最大 logit 预测。
        architecture (str): 用于确定输入尺寸和特征编码器的布局名。
        embedding_dim (int): 线性分类头输入特征宽度。
        training (ClassificationTrainingConfig): 批次、早停及 SGD 设置。
        amp (bool): 是否使用 CUDA FP16 混合精度训练。
        batched_images (bool): 训练图像和标签是否按批在设备上读取。
        affine_copies (int): 每张训练图附加的仿射副本数，验证和测试沿用原图。
    """

    supported_architectures: ClassVar[tuple[str, ...]] = ("spatial28", "paper81", "paper105")
    data_dir: Path
    run_dir: Path
    seed: int
    device: str
    threads: int
    training: ClassificationTrainingConfig
    architecture: str = "spatial28"
    embedding_dim: int = 128
    protocol: str = "one-shot"
    amp: bool = False
    batched_images: bool = False
    affine_copies: int = 0

    @property
    def uses_batched_images(self) -> bool:
        """仿射训练总是走批量路径，无增强时也可显式使用同一加载方式。
        Returns:
            bool: 是否使用设备端批量加载器。
        """
        enabled = self.batched_images or self.affine_copies > 0
        return enabled

    @property
    def image_size(self) -> int:
        """返回编码器要求的灰度图像边长。

        Returns:
            int: 预处理后方形灰度图的边长，单位为像素。
        """
        size = ARCHITECTURE_IMAGE_SIZES[self.architecture]
        return size

    def snapshot(self) -> dict:
        """将实验设置和绝对路径转换为可写入 JSON 的字典。

        Returns:
            dict: 可写入 config.json 的配置字典，保存路径字符串和嵌套训练设置。
        """
        values = asdict(self)
        values["data_dir"] = str(self.data_dir)
        values["run_dir"] = str(self.run_dir)
        # 批量无增强对照也记录零副本，历史配置保持原字段。
        if not self.uses_batched_images:
            del values["batched_images"]
            del values["affine_copies"]
        return values


def load_classification_config(
    path: Path, project_root: Path, *, config_type: type[ClassificationConfig] = ClassificationConfig,
) -> ClassificationConfig:
    """读取 TOML 配置，数据和运行目录以项目根目录为基准。

    Args:
        path (Path): 当前实验的 TOML 路径。
        project_root (Path): 数据目录、输出目录及旧预设路径的解析基准。
        config_type (type[ClassificationConfig]): 用于构建配置并校验编码器选项的分类配置类。

    Returns:
        ClassificationConfig: 完成参数校验和路径解析的分类配置。

    Raises:
        ValueError: 配置指定了无效的划分、编码器、设备或训练参数。
    """
    path = resolve_config_path(path, project_root)
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    config = build_classification_config(settings, project_root, config_type=config_type)
    return config


def build_classification_config(
    values: dict, project_root: Path, *, config_type: type[ClassificationConfig] = ClassificationConfig,
) -> ClassificationConfig:
    """将 TOML 字段转换为分类配置并检查数据、模型和训练参数。

    Args:
        values (dict): 已读取的配置字段，可含扩展任务自己的设置。
        project_root (Path): 数据目录和输出目录的相对路径基准。
        config_type (type[ClassificationConfig]): 当前分类任务使用的配置类。

    Returns:
        ClassificationConfig: 已解析路径并通过校验的配置。
    """
    settings = values.copy()
    training = ClassificationTrainingConfig(**settings.pop("training", {}))
    training.validate()

    for field_name in ("data_dir", "run_dir"):
        settings[field_name] = (project_root / settings[field_name]).resolve()
    config = config_type(training=training, **settings)
    if config.architecture not in config.supported_architectures:
        choices = " 或 ".join(config.supported_architectures)
        raise ValueError(f"architecture 需要是 {choices}")
    if config.protocol not in PROTOCOLS:
        raise ValueError("任务 4 的 protocol 需要是 one-shot 或 closed-set")
    if config.device not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("device 需要是 auto、cpu、mps 或 cuda")
    if type(config.seed) is not int or config.seed < 0:
        raise ValueError("随机种子需要是非负整数")
    if type(config.threads) is not int or config.threads < 1:
        raise ValueError("CPU 线程数需要是正整数")
    if type(config.embedding_dim) is not int or config.embedding_dim < 2:
        raise ValueError("embedding_dim 需要是至少为 2 的整数")
    if not isinstance(config.amp, bool):
        raise ValueError("amp 需要是 true 或 false")
    if not isinstance(config.batched_images, bool):
        raise ValueError("batched_images 需要是 true 或 false")
    if type(config.affine_copies) is not int or config.affine_copies < 0:
        raise ValueError("affine_copies 需要是非负整数")
    return config
