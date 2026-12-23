"""加载任务 2 的网络、对比损失和训练配置。"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
import tomllib

from ..common.backbone import ARCHITECTURE_IMAGE_SIZES
from ..common.config import TrainingConfig, resolve_config_path
from ..task_t.model import FEATURE_DIM, VIT_ARCHITECTURES, vit_image_size


def validate_margin(margin: float) -> None:
    """检查间隔是否落在归一化嵌入的有效欧氏距离范围内。

    Args:
        margin (float): 希望异类对达到的最小欧氏距离。

    Raises:
        ValueError: 间隔不是 (0, 2) 内的有限数值。
    """
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ValueError("margin 需要是 (0, 2) 内的有限数值")
    if not isfinite(margin) or not 0 < margin < 2:
        raise ValueError("margin 需要是 (0, 2) 内的有限数值")


@dataclass(frozen=True)
class ContrastiveConfig:
    """任务 2 的数据、运行路径、共享编码器和优化参数。

    Attributes:
        data_dir (Path): Omniglot 数据目录。
        run_dir (Path): 保存检查点、训练日志与评测归档的目录。
        seed (int): 模型初始化、训练配对和验证查询采样的基础种子。
        device (str): 训练和评估所用的设备，auto 表示自动选择。
        threads (int): PyTorch CPU 算子的线程数。
        architecture (str): 决定输入边长的 CNN 布局。
        embedding_dim (int): L2 归一化前的嵌入宽度。
        margin (float): 异类图像对在欧氏距离下的惩罚阈值。
        training (TrainingConfig): 正负配对、仿射副本与 SGD 预算。
        amp (bool): 是否执行 CUDA FP16 混合精度训练。
        train_cross_drawer_negatives (bool): 是否只在训练时要求负对跨书写编号。
        matched_train_pairs (bool): 训练正负对是否共享锚图与候选书写编号。
        batched_pairs (bool): 是否在训练设备上批量读取配对并执行仿射。
        validation_interval_batches (int): 轮内验证的批次间隔，0 表示只在轮末验证。
        pair_sampling (str): 训练配对采样方式，fixed 表示整个运行复用同一批配对，
            epoch_random 表示每轮用新的种子重新采样配对和仿射副本。
        pair_mining (str): 异类对挖掘方式，none 表示随机负例，semi_hard 表示
            热身后从锚图书写编号内筛选间隔内的异类。matched_active 在原负例书写编号内筛选。
        mining_warmup_epochs (int): 半困难组开始挖掘前的随机训练轮数。
        mining_fraction (float): 热身后每轮尝试更换的异类对比例。
        mining_stop_epoch (int): 停止挖掘的轮次上限，0 表示热身后一直挖掘。
    """

    data_dir: Path
    run_dir: Path
    seed: int
    device: str
    threads: int
    training: TrainingConfig
    architecture: str = "spatial28"
    embedding_dim: int = 128
    margin: float = 1.0
    amp: bool = False
    train_cross_drawer_negatives: bool = False
    matched_train_pairs: bool = False
    batched_pairs: bool = False
    validation_interval_batches: int = 0
    pair_sampling: str = "fixed"
    pair_mining: str = "none"
    mining_warmup_epochs: int = 5
    mining_fraction: float = 0.5
    mining_stop_epoch: int = 0

    @property
    def image_size(self) -> int:
        """返回当前卷积布局对应的输入边长。

        Returns:
            int: 正方形输入图像的边长，单位为像素。
        """
        if self.architecture in VIT_ARCHITECTURES:
            size = vit_image_size(self.architecture)
        else:
            size = ARCHITECTURE_IMAGE_SIZES[self.architecture]
        return size

    def snapshot(self) -> dict:
        """将完整配置转换为可写入 JSON 的实验记录。

        Returns:
            dict: 保留训练配置、将路径转换为字符串的运行记录。
        """
        values = asdict(self)
        values["data_dir"] = str(self.data_dir)
        values["run_dir"] = str(self.run_dir)
        # 保持旧预设的归档字段，只记录启用的新增选项。
        for field in ("matched_train_pairs", "batched_pairs"):
            if not values[field]:
                del values[field]
        if self.validation_interval_batches == 0:
            del values["validation_interval_batches"]
        if self.pair_sampling == "fixed":
            del values["pair_sampling"]
        if self.pair_mining == "none":
            del values["pair_mining"]
            del values["mining_warmup_epochs"]
            del values["mining_fraction"]
            del values["mining_stop_epoch"]
        elif self.mining_stop_epoch == 0:
            del values["mining_stop_epoch"]
        return values


def load_contrastive_config(path: Path, project_root: Path) -> ContrastiveConfig:
    """读取任务 2 的 TOML，校验设置并解析相对于项目的路径。

    Args:
        path (Path): 任务 2 配置文件。
        project_root (Path): 配置中相对数据路径和运行路径的基准目录。

    Returns:
        ContrastiveConfig: 可用于启动实验的完整配置。
    """
    path = resolve_config_path(path, project_root)
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    training = TrainingConfig(**settings.pop("training", {}))
    training.validate()
    for field_name in ("data_dir", "run_dir"):
        settings[field_name] = (project_root / settings[field_name]).resolve()
    config = ContrastiveConfig(training=training, **settings)
    allowed_architectures = {"spatial28", "paper81", "paper105", *VIT_ARCHITECTURES}
    if config.architecture not in allowed_architectures:
        raise ValueError("任务 2 的 architecture 需要是课程 CNN、论文 CNN 或受支持的 ViT 布局")
    if config.architecture in VIT_ARCHITECTURES and config.embedding_dim != FEATURE_DIM:
        raise ValueError(f"ViT 布局的 embedding_dim 需要是 {FEATURE_DIM}")
    if config.device not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("device 需要是 auto、cpu、mps 或 cuda")
    if config.seed < 0 or config.threads < 1:
        raise ValueError("随机种子需要为非负值，CPU 线程数需要大于 0")
    if type(config.embedding_dim) is not int or config.embedding_dim < 2:
        raise ValueError("embedding_dim 需要是至少为 2 的整数")
    if not isinstance(config.amp, bool):
        raise ValueError("amp 需要是 true 或 false")
    if not isinstance(config.train_cross_drawer_negatives, bool):
        raise ValueError("train_cross_drawer_negatives 需要是 true 或 false")
    if not isinstance(config.matched_train_pairs, bool) or not isinstance(config.batched_pairs, bool):
        raise ValueError("matched_train_pairs 和 batched_pairs 需要是 true 或 false")
    if config.matched_train_pairs and config.train_cross_drawer_negatives:
        raise ValueError("共享锚图已经保证跨书写编号，请只启用一种配对选项")
    interval = config.validation_interval_batches
    if type(interval) is not int or interval < 0:
        raise ValueError("validation_interval_batches 需要是非负整数")
    if config.pair_sampling not in ("fixed", "epoch_random"):
        raise ValueError("pair_sampling 需要是 fixed 或 epoch_random")
    if config.pair_mining not in ("none", "semi_hard", "matched_active"):
        raise ValueError("pair_mining 需要是 none、semi_hard 或 matched_active")
    if config.pair_mining == "matched_active" and not config.matched_train_pairs:
        raise ValueError("matched_active 需要启用 matched_train_pairs，才能保留正负对的书写编号")
    if type(config.mining_warmup_epochs) is not int or config.mining_warmup_epochs < 0:
        raise ValueError("mining_warmup_epochs 需要是非负整数")
    if type(config.mining_stop_epoch) is not int or config.mining_stop_epoch < 0:
        raise ValueError("mining_stop_epoch 需要是非负整数")
    if config.pair_mining != "none" and config.mining_stop_epoch:
        if config.mining_stop_epoch <= config.mining_warmup_epochs:
            raise ValueError("mining_stop_epoch 需要大于 mining_warmup_epochs")
    fraction = config.mining_fraction
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("mining_fraction 需要是 (0, 1] 内的有限数值")
    if not 0 < fraction <= 1:
        raise ValueError("mining_fraction 需要是 (0, 1] 内的有限数值")
    validate_margin(config.margin)
    return config
