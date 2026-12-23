"""任务 3 的三元组预算、共享编码器及训练设置。"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
import tomllib

from ..common.backbone import ARCHITECTURE_IMAGE_SIZES
from ..common.config import resolve_config_path
from ..task_t.model import FEATURE_DIM, VIT_ARCHITECTURES, vit_image_size


def validate_margin(margin: float) -> None:
    """校验归一化嵌入的平方距离间隔，合法范围为 (0, 4)。

    Args:
        margin (float): 负样本平方距离相对正样本平方距离所需的最小差。

    Raises:
        ValueError: 间隔不是 (0, 4) 内的有限数值。
    """
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ValueError("margin 需要是 (0, 4) 内的有限数值")
    if not isfinite(margin) or not 0 < margin < 4:
        raise ValueError("margin 需要是 (0, 4) 内的有限数值")


@dataclass(frozen=True)
class TripletTrainingConfig:
    """保存每轮三元组采样策略、早停预算及 SGD 优化设置。

    Attributes:
        train_triplets (int): 每轮的基础训练三元组数。
        validation_triplets (int): 固定的诊断用验证三元组数。
        affine_copies (int): 每个训练三元组附加的仿射副本数。
        batch_size (int): 一个 SGD 批次的三元组数。
        max_epochs (int): 训练轮次上限。
        patience (int): 20-way 验证正确数连续未提高的早停轮数。
        learning_rate (float): SGD 初始学习率。
        learning_rate_decay (float): 每经过一轮乘到学习率上的系数。
        initial_momentum (float): 动量线性升温的起始值。
        maximum_momentum (float): 动量线性升温的上限。
        momentum_ramp_epochs (int): 动量从起始值升至上限所用的轮数。
        weight_decay (float): SGD 的权重衰减系数。
        num_workers (int): DataLoader 工作进程数。0 表示在主进程读取样本。
        sampling (str): 固定随机、逐轮随机或逐轮混入半困难负例。
        mining_warmup_epochs (int): 半困难组开始挖掘前的随机训练轮数。
        mining_fraction (float): 热身后每轮尝试更换负例的基础三元组比例。
        mining_stop_epoch (int): 停止挖掘的轮次上限，0 表示热身后一直挖掘。
    """

    train_triplets: int = 30000
    validation_triplets: int = 10000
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
    sampling: str = "fixed_random"
    mining_warmup_epochs: int = 5
    mining_fraction: float = 0.5
    mining_stop_epoch: int = 0

    def validate(self) -> None:
        """启动前检查三元组采样策略、训练预算和优化参数。

        Raises:
            ValueError: 采样策略、训练预算或优化参数超出有效范围。
        """
        positive_integers = (
            self.train_triplets, self.validation_triplets, self.batch_size,
            self.max_epochs, self.patience, self.momentum_ramp_epochs,
        )
        for value in positive_integers:
            if type(value) is not int or value < 1:
                raise ValueError("三元组数量、批大小、轮数、耐心和动量升温轮数需要是正整数")
        for value in (self.affine_copies, self.num_workers):
            if type(value) is not int or value < 0:
                raise ValueError("仿射副本与加载工作进程的数量需要是非负整数")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate 需要是有限的正数")
        if not 0 < self.learning_rate_decay <= 1:
            raise ValueError("learning_rate_decay 需要在 (0, 1] 内")
        if not 0 <= self.initial_momentum <= self.maximum_momentum < 1:
            raise ValueError("动量需要从 [0, 1) 内的初始值递增到上限")
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay 需要是有限的非负数")
        if self.sampling not in ("fixed_random", "epoch_random", "semi_hard"):
            raise ValueError("sampling 需要是 fixed_random、epoch_random 或 semi_hard")
        if type(self.mining_warmup_epochs) is not int or self.mining_warmup_epochs < 0:
            raise ValueError("mining_warmup_epochs 需要是非负整数")
        if type(self.mining_stop_epoch) is not int or self.mining_stop_epoch < 0:
            raise ValueError("mining_stop_epoch 需要是非负整数")
        if self.sampling == "semi_hard" and self.mining_stop_epoch:
            if self.mining_stop_epoch <= self.mining_warmup_epochs:
                raise ValueError("mining_stop_epoch 需要大于 mining_warmup_epochs")
        fraction = self.mining_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError("mining_fraction 需要是 (0, 1] 内的有限数值")
        if not 0 < fraction <= 1:
            raise ValueError("mining_fraction 需要是 (0, 1] 内的有限数值")

    def checkpoint_settings(self) -> dict:
        """返回影响训练的参数，供配置归档和检查点签名使用。

        固定随机沿用原检查点的字段，逐轮随机记录采样策略。
        挖掘设置仅在半困难组中参与签名。

        Returns:
            dict: 当前采样和训练设置，可直接写入实验归档。
        """
        values = asdict(self)
        if self.sampling != "semi_hard":
            del values["mining_warmup_epochs"]
            del values["mining_fraction"]
            del values["mining_stop_epoch"]
        elif self.mining_stop_epoch == 0:
            del values["mining_stop_epoch"]
        if self.sampling == "fixed_random":
            del values["sampling"]
        return values


@dataclass(frozen=True)
class TripletConfig:
    """任务 3 的数据、运行路径、模型设置和训练预算。

    Attributes:
        data_dir (Path): Omniglot 数据目录。
        run_dir (Path): 写入检查点、逐轮指标和测试结果的目录。
        seed (int): 模型初始化与三元组和验证查询采样的基础种子。
        device (str): 训练和测试所用的设备，auto 表示自动选择。
        threads (int): PyTorch CPU 算子的线程数。
        architecture (str): 决定输入边长的 CNN 布局。
        embedding_dim (int): 三支共享编码器的嵌入宽度。
        margin (float): 三元组损失要求的最小平方距离差。
        training (TripletTrainingConfig): 三元组采样和 SGD 训练设置。
        amp (bool): 是否使用 CUDA FP16 混合精度训练。
        batched_triplets (bool): 是否在训练设备上批量读取三元组和处理仿射。
        validation_interval_batches (int): 轮内验证的批次间隔，0 表示只在轮末验证。
    """

    data_dir: Path
    run_dir: Path
    seed: int
    device: str
    threads: int
    training: TripletTrainingConfig
    architecture: str = "spatial28"
    embedding_dim: int = 128
    margin: float = 0.2
    amp: bool = False
    batched_triplets: bool = False
    validation_interval_batches: int = 0

    @property
    def image_size(self) -> int:
        """返回当前编码器要求的输入边长。

        Returns:
            int: 正方形输入的边长，单位为像素。
        """
        if self.architecture in VIT_ARCHITECTURES:
            size = vit_image_size(self.architecture)
        else:
            size = ARCHITECTURE_IMAGE_SIZES[self.architecture]
        return size

    def snapshot(self) -> dict:
        """生成用于记录实验的 JSON 兼容配置。

        Returns:
            dict: 可直接写入 config.json 的配置记录，路径已转为字符串。
        """
        values = asdict(self)
        values["data_dir"] = str(self.data_dir)
        values["run_dir"] = str(self.run_dir)
        values["training"] = self.training.checkpoint_settings()
        # 仅在启用新加载方式时记录该字段，旧配置继续使用原格式。
        if not self.batched_triplets:
            del values["batched_triplets"]
        if self.validation_interval_batches == 0:
            del values["validation_interval_batches"]
        return values


def load_triplet_config(path: Path, project_root: Path) -> TripletConfig:
    """从 TOML 加载任务 3 配置，相对路径以项目根目录为基准。

    Args:
        path (Path): 本次运行的 TOML 路径。
        project_root (Path): 数据和输出目录的相对路径基准。

    Returns:
        TripletConfig: 校验通过、路径已解析的任务 3 配置。

    Raises:
        ValueError: 分辨率、嵌入宽度、间隔或训练预算不合法。
    """
    path = resolve_config_path(path, project_root)
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    training = TripletTrainingConfig(**settings.pop("training", {}))
    training.validate()
    for field_name in ("data_dir", "run_dir"):
        settings[field_name] = (project_root / settings[field_name]).resolve()
    config = TripletConfig(training=training, **settings)
    allowed_architectures = {"spatial28", "paper81", "paper105", *VIT_ARCHITECTURES}
    if config.architecture not in allowed_architectures:
        raise ValueError("任务 3 的 architecture 需要是课程 CNN、论文 CNN 或受支持的 ViT 布局")
    if config.architecture in VIT_ARCHITECTURES and config.embedding_dim != FEATURE_DIM:
        raise ValueError(f"ViT 布局的 embedding_dim 需要是 {FEATURE_DIM}")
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
    if not isinstance(config.batched_triplets, bool):
        raise ValueError("batched_triplets 需要是 true 或 false")
    interval = config.validation_interval_batches
    if type(interval) is not int or interval < 0:
        raise ValueError("validation_interval_batches 需要是非负整数")
    validate_margin(config.margin)
    return config
