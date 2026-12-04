"""加载任务 1 的 TOML 配置，并校验训练参数及论文配对组合。"""

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import tomllib

from ..common.backbone import ARCHITECTURE_IMAGE_SIZES, PAPER_STAGE_SIZES
from ..common.config import TrainingConfig, resolve_config_path
from .model import OPTIMIZER_LAYERS


PAPER_VARIANTS = {
    "30k": (30000, 0),
    "30k-affine": (30000, 8),
    "90k": (90000, 0),
    "90k-affine": (90000, 8),
    "150k": (150000, 0),
    "150k-affine": (150000, 8),
}


@dataclass(frozen=True)
class LayerConfig:
    """保存一层可选的学习率、动量上限和 L2 系数覆盖值。

    Attributes:
        learning_rate (float | None): 该层的初始学习率。None 表示沿用全局值。
        maximum_momentum (float | None): 该层的动量上限。None 表示沿用全局值。
        l2_penalty (float | None): 权重平方范数前的惩罚系数。None 表示沿用全局设置。
    """

    learning_rate: float | None = None
    maximum_momentum: float | None = None
    l2_penalty: float | None = None

    def validate(self, initial_momentum: float) -> None:
        """校验逐层覆盖值能否用于全局优化策略。

        Args:
            initial_momentum (float): 各层共同使用的动量起点。

        Raises:
            ValueError: 学习率或 L2 系数超出范围，或者动量上限不在初始动量与 1 之间。
        """
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("逐层学习率必须大于 0")
        if self.maximum_momentum is not None:
            if not initial_momentum <= self.maximum_momentum < 1:
                raise ValueError("逐层动量上限必须在全局初始动量与 1 之间")
        if self.l2_penalty is not None and self.l2_penalty < 0:
            raise ValueError("逐层 L2 系数必须为非负值")


@dataclass(frozen=True)
class Config:
    """任务 1 的数据、运行目录及训练设置。

    Attributes:
        data_dir (Path): Omniglot 数据目录。
        run_dir (Path): 保存训练状态和评估结果的运行目录。
        seed (int): 基础随机种子，供模型初始化、配对和验证采样使用。
        device (str): 运算设备，由 auto 自动选择或明确指定。
        threads (int): PyTorch CPU 算子的线程数。
        training (TrainingConfig): 配对预算、批次和全局 SGD 设置。
        architecture (str): 共享编码器的卷积布局。
        layers (dict[str, LayerConfig]): 按层名索引的优化参数覆盖值。
        amp (bool): 是否使用 CUDA FP16 混合精度训练。
        legacy_sgd (bool): 论文布局是否沿用早期 PyTorch SGD 的梯度动量缓冲。
        legacy_protocol (bool): 是否复跑旧归档的配对、验证抽样与优化规则。
        batched_pairs (bool): 是否在训练设备上按批读取配对并执行仿射。
        independent_train_pairs (bool): 是否单独将训练配对切换为旧式独立正负抽样。
        affine_before_resize (bool): 增强副本是否先在 105×105 原图上仿射，再缩到输入尺寸。
    """

    data_dir: Path
    run_dir: Path
    seed: int
    device: str
    threads: int
    training: TrainingConfig
    architecture: str = "valid28"
    layers: dict[str, LayerConfig] = field(default_factory=dict)
    amp: bool = False
    legacy_sgd: bool = False
    legacy_protocol: bool = False
    batched_pairs: bool = False
    independent_train_pairs: bool = False
    affine_before_resize: bool = False

    @property
    def image_size(self) -> int:
        """根据编码器布局获取网络输入的边长。

        Returns:
            int: 课程版为 28，尺寸对照为 32 或 81，论文版为 105。
        """
        size = ARCHITECTURE_IMAGE_SIZES[self.architecture]
        return size

    def snapshot(self) -> dict:
        """生成可写入 JSON 的完整实验配置。

        Returns:
            dict: 数据和运行目录已转换为字符串的配置副本。
        """
        values = asdict(self)
        values["data_dir"] = str(self.data_dir)
        values["run_dir"] = str(self.run_dir)
        return values


def load_config(path: Path, project_root: Path) -> Config:
    """解析 TOML 配置、补齐默认值并校验参数。

    Args:
        path (Path): TOML 配置文件的路径。
        project_root (Path): 配置中相对数据路径和运行路径的基准目录。

    Returns:
        Config: 包含绝对运行路径和已校验设置的实验配置。

    Raises:
        FileNotFoundError: 配置文件不存在。
        tomllib.TOMLDecodeError: TOML 语法不合法。
        TypeError: 配置包含数据类未定义的字段。
        ValueError: 训练、模型或设备设置不合法。
    """
    path = resolve_config_path(path, project_root)
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    training = TrainingConfig(**settings.pop("training", {}))
    training.validate()
    layers = {}
    for name, layer_values in settings.pop("layers", {}).items():
        if name not in OPTIMIZER_LAYERS:
            raise ValueError(f"未知的优化器层名称：{name}")
        layer = LayerConfig(**layer_values)
        layer.validate(training.initial_momentum)
        layers[name] = layer
    for field_name in ("data_dir", "run_dir"):
        settings[field_name] = (project_root / settings[field_name]).resolve()
    config = Config(training=training, layers=layers, **settings)
    if config.architecture not in ARCHITECTURE_IMAGE_SIZES:
        raise ValueError(f"architecture 需要为 {', '.join(ARCHITECTURE_IMAGE_SIZES)}")
    if config.device not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("device 需要是 auto、cpu、mps 或 cuda")
    if not isinstance(config.amp, bool):
        raise ValueError("amp 需要是 true 或 false")
    if not isinstance(config.legacy_sgd, bool) or (config.legacy_sgd and config.architecture != "paper105"):
        raise ValueError("legacy_sgd 只适用于 paper105，需要是布尔值")
    if not isinstance(config.legacy_protocol, bool):
        raise ValueError("legacy_protocol 需要是 true 或 false")
    if not isinstance(config.batched_pairs, bool) or not isinstance(config.independent_train_pairs, bool):
        raise ValueError("batched_pairs 和 independent_train_pairs 需要是 true 或 false")
    if not isinstance(config.affine_before_resize, bool):
        raise ValueError("affine_before_resize 需要是 true 或 false")
    if config.seed < 0 or config.threads < 1:
        raise ValueError("随机种子需要为非负值，CPU 线程数需要大于 0")
    return config


def select_paper_variant(config: Config, variant: str) -> Config:
    """应用论文表 1 的配对预算，并保留所选模式的模型和输入。

    Args:
        config (Config): 课程版或论文版的基础配置。
        variant (str): PAPER_VARIANTS 中定义的配对与增强组合名称。

    Returns:
        Config: 使用该组合的配对数量、增强副本数和运行目录前缀的配置副本。

    Raises:
        KeyError: 未定义所请求的组合名称。
    """
    pair_count, affine_copies = PAPER_VARIANTS[variant]
    training = replace(config.training, train_pairs=pair_count, affine_copies=affine_copies)
    run_dir = config.run_dir
    if config.architecture in PAPER_STAGE_SIZES:
        run_dir = run_dir.with_name(variant)
    elif variant != "30k":
        variant_name = f"{run_dir.name}_{variant}"
        run_dir = run_dir.with_name(variant_name)
    selected = replace(config, training=training, run_dir=run_dir)
    return selected
