"""读取闭集骨干对照的配置。"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
import tomllib
from typing import ClassVar

from ..common.config import resolve_config_path
from ..task4.config import ClassificationConfig, build_classification_config
from .model import (
    FEATURE_DIM, IMAGE_SIZE, UNSHUFFLE_81_ARCHITECTURE, VIT81_ARCHITECTURES, VIT_ARCHITECTURES, vit_image_size,
)


RECIPES = {"translation": "augmentation", "affine": "affine", "adamw": "optimizer"}


@dataclass(frozen=True)
class TranslationConfig:
    """训练图像沿每轴采样的最大整像素位移。

    Attributes:
        max_translation_pixels (int): 水平和垂直方向允许的最大偏移量。
    """

    max_translation_pixels: int = 1

    def validate(self, image_size: int = IMAGE_SIZE) -> None:
        """检查位移范围，保留图像内容的主体并限制边缘补零的范围。
        Args:
            image_size (int): 输入图像边长，用于限定最大平移像素。
        """
        maximum = self.max_translation_pixels
        if type(maximum) is not int or not 1 <= maximum < image_size // 2:
            raise ValueError(f"max_translation_pixels 需要是 1 至 {image_size // 2 - 1} 的整数")


@dataclass(frozen=True)
class AffineConfig:
    """训练图随机仿射变换的范围与启用概率。

    每个分量独立地以 component_probability 的概率启用，启用时在给定区间内
    均匀抽样。旋转、剪切与缩放沿用 Koch 等（2015）§3.2 的仿射参数范围；平移
    改为输入边长的比例，默认值与项目平移增强的 1 像素／28 像素相对幅度一致，
    使 28×28 与 81×81 拥有相近的相对位移。

    Attributes:
        max_rotation_degrees (float): 旋转角的绝对值上限，单位为度。
        max_shear (float): 两个方向剪切系数的绝对值上限。
        min_scale (float): 两轴缩放系数的抽样下界。
        max_scale (float): 两轴缩放系数的抽样上界。
        max_translation_fraction (float): 两轴平移的绝对值上限，按输入图边长换算。
        component_probability (float): 单独启用每个分量的概率。
    """

    max_rotation_degrees: float = 10.0
    max_shear: float = 0.3
    min_scale: float = 0.8
    max_scale: float = 1.2
    max_translation_fraction: float = 0.036
    component_probability: float = 0.5

    def validate(self) -> None:
        """核对各分量的取值范围。

        Raises:
            ValueError: 任一范围越界或不是有限数值。
        """
        values = (
            self.max_rotation_degrees, self.max_shear, self.min_scale, self.max_scale,
            self.max_translation_fraction, self.component_probability,
        )
        for value in values:
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("affine 的数值需要是有限数值")
        if not 0 <= self.max_rotation_degrees < 180:
            raise ValueError("affine.max_rotation_degrees 需要在 [0, 180) 内")
        if not 0 <= self.max_shear < 1:
            raise ValueError("affine.max_shear 需要在 [0, 1) 内")
        if not 0 < self.min_scale <= self.max_scale:
            raise ValueError("affine 的缩放需要满足 0 < min_scale <= max_scale")
        if not 0 <= self.max_translation_fraction < 0.5:
            raise ValueError("affine.max_translation_fraction 需要在 [0, 0.5) 内")
        if not 0 <= self.component_probability <= 1:
            raise ValueError("affine.component_probability 需要在 [0, 1] 内")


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
        """核对优化器数值及预热完成后的余弦衰减轮数。
        Args:
            max_epochs (int): 训练总轮数，用于约束预热轮数。
        """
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
        augmentation (TranslationConfig | None): 可选的训练图整像素平移参数。
        affine (AffineConfig | None): 可选的训练图随机仿射参数。
        optimizer (AdamWConfig | None): 可选的 AdamW 参数，省略时沿用 SGD。
    """

    supported_architectures: ClassVar[tuple[str, ...]] = ("spatial28", *VIT_ARCHITECTURES)
    augmentation: TranslationConfig | None = None
    affine: AffineConfig | None = None
    optimizer: AdamWConfig | None = None

    @property
    def image_size(self) -> int:
        """按布局读取闭集原图的目标边长。
        Returns:
            int: 输入图像边长。
        """
        size = vit_image_size(self.architecture)
        return size

    def recipe_settings(self) -> dict:
        """返回实际启用的方案，用于归档和检查点签名。
        Returns:
            dict: 方案名到配置字典的映射。
        """
        values = {}
        for name in RECIPES.values():
            settings = getattr(self, name)
            if settings is not None:
                values[name] = asdict(settings)
        return values

    def snapshot(self) -> dict:
        """序列化配置，只为启用了相应方案的归档写入新增字段。
        Returns:
            dict: 可写入 JSON 的完整配置。
        """
        values = super().snapshot()
        for key in RECIPES.values():
            if values.get(key) is None:
                values.pop(key, None)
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
        if "augmentation" in values or "affine" in values or "optimizer" in values:
            raise ValueError("--recipe 需要搭配未定义额外训练方案的基础配置")
        recipe_path = project_root / "configs" / "task-t" / "recipes" / f"{recipe}.toml"
        with recipe_path.open("rb") as stream:
            recipe_values = tomllib.load(stream)
        if recipe_values.keys() != {RECIPES[recipe]}:
            raise ValueError(f"实验方案 TOML 需要只定义 [{RECIPES[recipe]}]")
        values.update(recipe_values)
        run_dir = Path(values["run_dir"])
        values["run_dir"] = run_dir.with_name(f"{run_dir.name}-{recipe}")

    if "augmentation" in values:
        values["augmentation"] = TranslationConfig(**values["augmentation"])
    if "affine" in values:
        affine = AffineConfig(**values["affine"])
        affine.validate()
        values["affine"] = affine
    if "optimizer" in values:
        values["optimizer"] = AdamWConfig(**values["optimizer"])

    config = build_classification_config(values, project_root, config_type=BackboneComparisonConfig)
    # 位移范围按最终布局的输入边长校验，缺少 architecture 时也能给出明确的方案限制错误。
    if config.augmentation is not None:
        config.augmentation.validate(config.image_size)
    if config.protocol != "closed-set":
        raise ValueError("骨干对照使用任务 4 方式 2，protocol 需要是 closed-set")
    if config.embedding_dim != FEATURE_DIM:
        raise ValueError(f"骨干对照的 embedding_dim 需要是 {FEATURE_DIM}")
    if config.recipe_settings() and config.architecture not in VIT_ARCHITECTURES:
        raise ValueError("平移、仿射与 AdamW 实验方案需要使用 ViT 架构")
    if config.optimizer is not None:
        config.optimizer.validate(config.training.max_epochs)
    return config

@dataclass(frozen=True)
class OneShotTransformerConfig(BackboneComparisonConfig):
    """任务 4 方式 1 的 Transformer 分类器配置。

    训练字符来自 30 个训练字母表（964 类），验证和测试字符属于未见字母表。
    分类头只在训练时提供监督；评估改用分类头之前的特征做 20-way 最近邻，
    因此协议仍是任务 4 方式 1 的「分类训练 + 特征最近邻」。

    Attributes:
        protocol (str): 固定为 one-shot。
        architecture (str): 允许 81×81 的轻量 ViT 布局。
    """

    supported_architectures: ClassVar[tuple[str, ...]] = VIT81_ARCHITECTURES
    architecture: str = UNSHUFFLE_81_ARCHITECTURE
    protocol: str = "one-shot"
    feature_activation: str = "relu"


def load_one_shot_transformer_config(
    path: Path, project_root: Path, *, recipe: str | None = None,
) -> OneShotTransformerConfig:
    """读取任务 4 方式 1 的 ViT 分类器配置。

    Args:
        path (Path): 指定 81×81 ViT 的 TOML。
        project_root (Path): 数据和运行目录的相对路径基准。
        recipe (str | None): 可选的独立平移、仿射或 AdamW 方案。

    Returns:
        OneShotTransformerConfig: 通过协议、编码器和训练方案校验的配置。

    Raises:
        ValueError: 使用闭集协议、CNN 布局、仿射副本批量路径或无效训练参数。
    """
    path = resolve_config_path(path, project_root)
    with path.open("rb") as stream:
        values = tomllib.load(stream)

    if recipe is not None:
        if recipe not in RECIPES:
            raise ValueError(f"未知实验方案：{recipe}")
        # 命名方案始终叠加到干净基线，并用独立的输出目录前缀。
        if any(name in values for name in RECIPES.values()):
            raise ValueError("--recipe 需要搭配未定义额外训练方案的基础配置")
        recipe_path = project_root / "configs" / "task-t" / "recipes" / f"{recipe}.toml"
        with recipe_path.open("rb") as stream:
            recipe_values = tomllib.load(stream)
        recipe_table = RECIPES[recipe]
        if recipe_values.keys() != {recipe_table}:
            raise ValueError(f"实验方案 TOML 需要只定义 [{recipe_table}]")
        values.update(recipe_values)
        run_dir = Path(values["run_dir"])
        values["run_dir"] = run_dir.with_name(f"{run_dir.name}-{recipe}")

    if "augmentation" in values:
        values["augmentation"] = TranslationConfig(**values["augmentation"])
    if "affine" in values:
        affine = AffineConfig(**values["affine"])
        affine.validate()
        values["affine"] = affine
    if "optimizer" in values:
        values["optimizer"] = AdamWConfig(**values["optimizer"])

    config = build_classification_config(values, project_root, config_type=OneShotTransformerConfig)
    if config.protocol != "one-shot":
        raise ValueError("ViT 分类器使用任务 4 方式 1，protocol 需要是 one-shot")
    if config.feature_activation not in ("relu", "identity"):
        raise ValueError("feature_activation 需要是 relu 或 identity")
    if config.embedding_dim != FEATURE_DIM:
        raise ValueError(f"ViT 分类器的 embedding_dim 需要是 {FEATURE_DIM}")
    if config.uses_batched_images:
        raise ValueError("方式 1 的 ViT 对照使用 [affine] 逐轮重采样，不支持 affine_copies 或 batched_images")
    if config.augmentation is not None:
        config.augmentation.validate(config.image_size)
    if config.optimizer is not None:
        config.optimizer.validate(config.training.max_epochs)
    return config
