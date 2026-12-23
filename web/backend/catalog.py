"""从本地实验归档识别可演示的模型，并保留原始成绩和配置。"""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from omniglot_learning.common.backbone import ARCHITECTURE_IMAGE_SIZES
from omniglot_learning.experiment.data import IMAGE_SIZE
from omniglot_learning.task_t.model import VIT_ARCHITECTURES

TASKS = {
    "task1": ("Koch 孪生网络", "20-way · 相似度", "用共享卷积特征的加权绝对差，比较一张查询图和 20 张候选图。"),
    "task2": ("对比损失", "20-way · 最近邻", "比较归一化嵌入之间的距离，观察同类拉近与异类间隔。"),
    "task3": ("三元组网络", "20-way · 最近邻", "让锚点更靠近正例，观察负例选择和平方距离间隔。"),
    "task4-one": ("CNN 特征检索", "20-way · 特征迁移", "从训练字符分类器取出特征，再识别未见字符。"),
    "task4-closed": ("CNN 闭集分类", "闭集 · 1,623 类", "把一张图映射到所有已知字符类别的 logits。"),
    "task-t": ("Vision Transformer", "闭集 · 1,623 类", "从图像 token 追踪位置、注意力、编码器与分类头。"),
    "experiment": ("同字母表扩展", "20-way · 局部匹配", "结合全局余弦与局部笔画匹配，在固定题库中预测。"),
    "task5": ("结果分析", "实验图件与统计", "对照数据划分、识别准确率、训练成本与逐题变化。"),
}

PREFERRED = {
    "task1": "task1_course_90k_20261119-000245",
    "task2": "task2_course_90k-margin-1.5_20261121-090927",
    "task3": "task3_course_seed42_epoch_random-margin-0.5_20261122-215107",
    "task4-one": "task4/course-wd-5e-4/one-shot_20261121-133119",
    "task4-closed": "task4/course-wd-5e-4/closed-set_20261121-133337",
    "task-t": "task-t/transformer_conv_mean_pool_300epochs-translation/closed-set_20261122-085852",
    "experiment": "experiment/02-local-rotations-seed42",
}

CHARTS = (
    ("overview", "fig01_data_protocols", "两类数据划分"),
    ("overview", "fig02_main_accuracy_cost", "准确率与训练成本"),
    ("task1", "fig03_task1_verification", "成对检验与论文对照"),
    ("task1", "fig04_task1_learning_diagnostics", "任务 1 训练诊断"),
    ("task2", "fig05_task2_margin_and_pool", "间隔与配对池"),
    ("task2", "fig06_task2_sampling_and_input", "配对策略与图像尺寸"),
    ("task2", "fig07_task2_learning_diagnostics", "任务 2 训练诊断"),
    ("task3", "fig08_task3_margin_grid", "三元组间隔"),
    ("task3", "fig09_task3_sampling_learning", "固定、重采样与半困难负例"),
    ("task3", "fig10_task3_mining_diagnostics", "困难样本诊断"),
    ("task4", "fig11_task4_protocol_learning_curves", "CNN 两种评估口径"),
    ("task4", "fig12_task4_weight_decay", "权重衰减"),
    ("task4", "fig13_task4_closed_set_errors", "闭集混淆"),
    ("task-t", "fig14_transformer_ablations", "Transformer 消融"),
    ("task-t", "fig15_transformer_tradeoffs", "Transformer 容量与成本"),
    ("paired", "fig16_paired_lake_results", "Lake 逐题比较"),
    ("paired", "fig17_original_glyph_errors", "原始字形错例"),
)


def read_json(path: Path) -> dict:
    """读取归档 JSON，可选指标不存在时返回空对象。
    Args:
        path (Path): 归档中的 JSON 文件路径。
    Returns:
        dict: 解析后的字典；文件不存在时返回空字典。
    """
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    return data


@dataclass(frozen=True)
class Run:
    """与一个本地预训练检查点绑定的演示配置。"""

    identifier: str
    task: str
    directory: Path
    checkpoint: Path
    config: dict[str, Any]
    metrics: dict[str, Any]
    validation: dict[str, Any]

    @property
    def image_size(self) -> int:
        """读取原模型输入的边长。
        Returns:
            int: 模型输入的图像边长。
        """
        if self.task == "experiment":
            image_size = self.config.get("image_size", IMAGE_SIZE)
        else:
            image_size = ARCHITECTURE_IMAGE_SIZES.get(self.config["architecture"], 28)
        return image_size

    @property
    def distance(self) -> str:
        """任务 2 使用该次运行在验证集上选出的最近邻距离。
        Returns:
            str: 最近邻距离名称，默认为欧氏距离。
        """
        metric = self.metrics.get("distance_metric", self.validation.get("distance_metric"))
        distance = metric or "euclidean"
        return distance

    def metadata(self) -> dict:
        """导出浏览器所需的配置和成绩，去除机器上的绝对路径。
        Returns:
            dict: 归档摘要，供目录页和预测页展示。
        """
        train = self.config.get("training", {})
        validation_epoch = self.validation.get("best_epoch", self.validation.get("epoch"))
        epoch = self.metrics.get("best_epoch", validation_epoch)
        accuracy = self.metrics.get("one_shot_accuracy", self.metrics.get("accuracy"))
        affine_copies = train.get("affine_copies", self.config.get("affine", 0))
        max_translation = self.config.get("augmentation", {}).get("max_translation_pixels")
        if self.task == "experiment":
            optimizer_name = "AdamW"
        else:
            optimizer_name = "SGD"
        optimizer = self.config.get("optimizer", {}).get("name", optimizer_name)
        metadata = {
            "id": self.identifier,
            "label": self.identifier,
            "task": self.task,
            "imageSize": self.image_size,
            "architecture": self.config.get("architecture", "SpatialEncoder"),
            "seed": self.config.get("seed"),
            "accuracy": accuracy,
            "epoch": epoch,
            "metric": self.distance,
            "margin": self.config.get("margin"),
            "sampling": train.get("sampling"),
            "crossDrawer": self.config.get("train_cross_drawer_negatives", False),
            "affine": affine_copies,
            "translation": max_translation,
            "optimizer": optimizer,
            "preferred": self.identifier == PREFERRED.get(self.task),
        }
        return metadata


def identify_task(config: dict) -> str | None:
    """根据协议和训练配置识别任务，兼容历史及批量目录。
    Args:
        config (dict): 归档中的训练与评估配置。
    Returns:
        str | None: 任务标识；无法识别时返回 None。
    """
    if "classes" in config and "episode_batch" in config:
        return "experiment"
    architecture = config.get("architecture")
    if architecture in VIT_ARCHITECTURES:
        return "task-t"
    if architecture not in ARCHITECTURE_IMAGE_SIZES:
        return None
    protocol = config.get("protocol")
    if protocol in {"one-shot", "closed-set"}:
        if protocol == "one-shot":
            task = "task4-one"
        else:
            task = "task4-closed"
        return task
    training = config.get("training", {})
    if "train_triplets" in training:
        return "task3"
    if "train_pairs" in training:
        if "margin" in config:
            task = "task2"
        else:
            task = "task1"
        return task
    return None


def discover_runs(root: Path) -> dict[str, Run]:
    """列出能使用已选权重演示的本地归档，无需启动任何训练。
    Args:
        root (Path): 归档根目录。
    Returns:
        dict[str, Run]: 以相对路径为键的可用运行记录。
    """
    found = {}
    for file in sorted(root.rglob("config.json")):
        directory = file.parent
        identifier = directory.relative_to(root).as_posix()
        try:
            config = read_json(file)
            task = identify_task(config)
            if task is None:
                continue
            if task == "experiment":
                checkpoint_name = "best.pt"
            else:
                checkpoint_name = "checkpoint.pt"
            checkpoint = directory / checkpoint_name
            if not checkpoint.is_file():
                continue
            metrics = read_json(directory / "metrics.json")
            validation = read_json(directory / "validation.json")
            if not metrics and not validation and task not in {"task1"}:
                continue
            found[identifier] = Run(identifier, task, directory, checkpoint, config, metrics, validation)
        except (OSError, TypeError, ValueError):
            # 训练中的半写入或不完整归档可在下一次启动后重新发现。
            continue
    return found


def analysis_data(report_dir: Path) -> dict:
    """提供已发布的统计图、主结果和归档汇总。
    Args:
        report_dir (Path): 报告输出目录。
    Returns:
        dict: 摘要指标、运行清单与图件目录。
    """
    summary = read_json(report_dir / "analysis_summary.json")
    rows = []
    inventory = report_dir / "run_inventory.csv"
    if inventory.is_file():
        with inventory.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    charts = []
    for group, name, label in CHARTS:
        if (report_dir / f"{name}.png").is_file():
            chart = {"group": group, "id": name, "label": label}
            charts.append(chart)
    data = {
        "summary": summary,
        "inventory": rows,
        "charts": charts,
    }
    return data
