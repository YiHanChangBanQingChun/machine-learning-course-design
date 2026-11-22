"""读取 28×28 闭集骨干对照的配置。"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
import tomllib
from typing import ClassVar

from ..common.config import resolve_config_path
from ..task4.config import ClassificationConfig, build_classification_config
from .model import FEATURE_DIM, IMAGE_SIZE, VIT_ARCHITECTURES


RECIPES = {"translation": "augmentation", "adamw": "optimizer"}


@dataclass(frozen=True)
class TranslationConfig:
    """训练图像沿每轴采样的最大整像素位移。

    Attributes:
        max_translation_pixels (int): 水平和垂直方向允许的最大偏移量。
    """

    max_translation_pixels: int = 1

    def validate(self) -> None:
        """检查位移范围，保留至少一行和一列原图像素。"""
        maximum = self.max_translation_pixels
        if type(maximum) is not int or not 1 <= maximum < IMAGE_SIZE:
            raise ValueError(f"max_translation_pixels 需要是 1 至 {IMAGE_SIZE - 1} 的整数")


@dataclass(frozen=True)
class AdamWConfig:
    """保存 AdamW 与其逐轮学习率的配置。

    Attributes:
        name (str): 优化器类型，记录在实验归档中。
        learning_rate (float): 线性预热结束时的峰值学习率。
        weight_decay (float): AdamW 的解耦权重衰减系数。
        warmup_epochs (int): 从初始学习率升至峰值所需的轮数。
        min_learning_rate (float): 余弦衰减在总轮次上限处的学习率。
    """

    name: str = "adamw"
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    warmup_epochs: int = 5
    min_learning_rate: float = 0.000003

    def validate(self, max_epochs: int) -> None:
        """核对优化器数值及预热完成后的余弦衰减轮数。"""
        if self.name != "adamw":
            raise ValueError("optimizer.name 需要是 adamw，省略该表时使用原 SGD")
        if type(self.warmup_epochs) is not int or not 1 <= self.warmup_epochs < max_epochs:
            raise ValueError("warmup_epochs 需要是小于 max_epochs 的正整数")
        for name in ("learning_rate", "min_learning_rate", "weight_decay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"optimizer.{name} 需要是有限数值")
        if not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError("学习率需要满足 0 < min_learning_rate <= learning_rate")
        if self.weight_decay < 0:
            raise ValueError("optimizer.weight_decay 需要是非负数")


@dataclass(frozen=True)
class BackboneComparisonConfig(ClassificationConfig):
    """保存闭集骨干配置及可选的训练增强与优化方案。

    Attributes:
        augmentation (TranslationConfig | None): 可选的训练图平移参数。
        optimizer (AdamWConfig | None): 可选的 AdamW 参数，省略时沿用 SGD。
    """

    supported_architectures: ClassVar[tuple[str, ...]] = ("spatial28", *VIT_ARCHITECTURES)
    augmentation: TranslationConfig | None = None
    optimizer: AdamWConfig | None = None

    @property
    def image_size(self) -> int:
        """两个 backbone 共用课程版的图像边长。

        Returns:
            int: 课程版 28×28 输入图像的边长，单位为像素。
        """
        return IMAGE_SIZE

    def recipe_settings(self) -> dict:
        """返回实际启用的方案，用于归档和检查点签名。"""
        values = {}
        if self.augmentation is not None:
            values["augmentation"] = asdict(self.augmentation)
        if self.optimizer is not None:
            values["optimizer"] = asdict(self.optimizer)
        return values

    def snapshot(self) -> dict:
        """序列化配置，只为启用了相应方案的归档写入新增字段。"""
        values = super().snapshot()
        for key in RECIPES.values():
            if values[key] is None:
                del values[key]
        return values


def load_backbone_comparison_config(
    path: Path, project_root: Path, *, recipe: str | None = None,
) -> BackboneComparisonConfig:
    """复用任务 4 的配置读取，校验闭集协议与分类头输入宽度。

    Args:
        path (Path): 指定 CNN 或 ViT 的对照 TOML。
        project_root (Path): 数据和输出目录的相对路径基准。
        recipe (str | None): 可选的独立平移或 AdamW 实验方案。

    Returns:
        BackboneComparisonConfig: 用于任务 4 方式 2 的骨干对照配置。

    Raises:
        ValueError: 未使用闭集协议、特征宽度不符或基础配置无效。
    """
    path = resolve_config_path(path, project_root)
    with path.open("rb") as stream:
        values = tomllib.load(stream)

    if recipe is not None:
        if recipe not in RECIPES:
            raise ValueError(f"未知实验方案：{recipe}")
        # 命名方案始终叠加到干净基线，并用独立的输出目录前缀。
        if "augmentation" in values or "optimizer" in values:
            raise ValueError("--recipe 需要搭配未定义额外训练方案的基础配置")
        recipe_path = project_root / "configs" / "task-cnn" / "recipes" / f"{recipe}.toml"
        with recipe_path.open("rb") as stream:
            recipe_values = tomllib.load(stream)
        if recipe_values.keys() != {RECIPES[recipe]}:
            raise ValueError(f"实验方案 TOML 需要只定义 [{RECIPES[recipe]}]")
        values.update(recipe_values)
        run_dir = Path(values["run_dir"])
        values["run_dir"] = run_dir.with_name(f"{run_dir.name}-{recipe}")

    if "augmentation" in values:
        augmentation = TranslationConfig(**values["augmentation"])
        augmentation.validate()
        values["augmentation"] = augmentation
    if "optimizer" in values:
        values["optimizer"] = AdamWConfig(**values["optimizer"])

    config = build_classification_config(values, project_root, config_type=BackboneComparisonConfig)
    if config.protocol != "closed-set":
        raise ValueError("骨干对照使用任务 4 方式 2，protocol 需要是 closed-set")
    if config.embedding_dim != FEATURE_DIM:
        raise ValueError(f"骨干对照的 embedding_dim 需要是 {FEATURE_DIM}")
    if config.recipe_settings() and config.architecture not in VIT_ARCHITECTURES:
        raise ValueError("平移与 AdamW 实验方案需要使用 ViT 架构")
    if config.optimizer is not None:
        config.optimizer.validate(config.training.max_epochs)
    return config
