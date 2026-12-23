"""读取任务 4 方式 2 的归档，核对 CNN 和 ViT 的对照条件。"""

from collections import Counter
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .model import VIT_ARCHITECTURES, vit_image_size

NUM_CLASSES = 1623
EVALUATION_IMAGE_COUNT = NUM_CLASSES * 4
PROTOCOL = "closed-set"
VALIDATION_CHANGES = ("architecture", "translation", "affine", "optimizer", "training_budget")


def _read_classification_metrics(record: dict, source: Path) -> dict:
    """核对正确数和准确率，并返回平均交叉熵与准确率。

    Args:
        record (dict): 已保存的闭集验证或测试指标。
        source (Path): 用于错误信息的归档文件路径。

    Returns:
        dict: 含样本数、正确数、准确率和平均交叉熵的字典。

    Raises:
        ValueError: 记录的样本数、正确数、准确率或交叉熵不合法。
    """
    correct = record["correct"]
    trial_count = record["trial_count"]
    if trial_count != EVALUATION_IMAGE_COUNT or not 0 <= correct <= trial_count:
        raise ValueError(f"样本数或正确数不符合方式 2 的划分：{source}")
    accuracy = record["accuracy"]
    cross_entropy = record["cross_entropy"]
    if not isclose(accuracy, correct / trial_count):
        raise ValueError(f"准确率和正确数不一致：{source}")
    if not isfinite(cross_entropy) or cross_entropy < 0:
        raise ValueError(f"交叉熵需要是有限的非负值：{source}")
    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "trial_count": trial_count,
        "cross_entropy": cross_entropy,
    }
    return metrics


def _read_validation(run_dir: Path, architectures: tuple[str, ...]) -> tuple[dict, dict, list[dict[str, str]]]:
    """读取选模时可用的训练条件、验证结果和耗时。

    Args:
        run_dir (Path): 已完成训练的闭集归档。
        architectures (tuple[str, ...]): 此次对照允许的编码器布局。

    Returns:
        tuple[dict, dict, list[dict[str, str]]]: 对照设置、验证摘要和逐轮验证日志。

    Raises:
        ValueError: 数据、架构或最佳验证记录与实验协议或逐轮日志不符。
    """
    records = {}
    names = ("config", "split", "environment", "validation")
    for name in names:
        path = run_dir / f"{name}.json"
        records[name] = json.loads(path.read_text(encoding="utf-8"))

    config = records["config"]
    split = records["split"]
    environment = records["environment"]
    validation_record = records["validation"]
    if config["protocol"] != PROTOCOL or validation_record["protocol"] != PROTOCOL:
        raise ValueError(f"需要任务 4 方式 2 的归档：{run_dir}")
    if config["architecture"] not in architectures:
        raise ValueError(f"归档的 backbone 应属于 {architectures}：{run_dir}")
    image_size = vit_image_size(config["architecture"])
    expected_shape = [1, image_size, image_size]
    if split["image_shape"] != expected_shape or split["splits"]["train"]["character_count"] != NUM_CLASSES:
        raise ValueError(f"需要 {image_size}×{image_size} 输入和 1,623 类闭集分类：{run_dir}")
    if config["embedding_dim"] != 128:
        raise ValueError(f"对照使用 128 维分类特征：{run_dir}")

    validation = _read_classification_metrics(validation_record, run_dir / "validation.json")
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    best_epoch = validation_record["best_epoch"]
    if not 1 <= best_epoch <= len(history):
        raise ValueError(f"最佳验证轮次超出日志范围：{run_dir}")
    best_row = history[best_epoch - 1]
    if not isclose(float(best_row["validation_accuracy"]), validation["accuracy"]):
        raise ValueError(f"最佳轮次的日志与验证归档不一致：{run_dir}")
    # seconds 包含训练和验证，可以在访问测试集前比较训练成本。
    epoch_seconds = []
    for row in history:
        epoch_seconds.append(float(row["seconds"]))
    timing_conditions = {
        "training_device": environment["device"],
        "torch_version": environment["torch_version"],
        "threads": config["threads"],
    }
    settings = {
        "split_sha256": split["sha256"],
        "seed": config["seed"],
        "training": config["training"],
        "training_precision": environment["training_precision"],
        "amp": config["amp"],
    }
    summary = {
        "run_dir": str(run_dir),
        "architecture": config["architecture"],
        "validation": validation,
        "best_epoch": best_epoch,
        "completed_epochs": len(history),
        "parameter_count": environment["parameter_count"],
        "median_epoch_seconds": median(epoch_seconds),
        "timing_conditions": timing_conditions,
    }
    # 旧归档省略训练增强和优化方案，分别表示无增强和任务 4 的 SGD。
    for name in ("augmentation", "affine", "optimizer"):
        if name in config:
            settings[name] = config[name]
            summary[name] = config[name]
    return settings, summary, history


def _check_training_budget(base_settings: dict, settings: dict) -> tuple[int, int]:
    """核对两组 SGD 配置只有训练轮次上限不同，并返回这两个上限。
    Args:
        base_settings (dict): 基线运行的配置字典。
        settings (dict): 对照运行的配置字典。
    Returns:
        tuple[int, int]: 基线和对照的 max_epochs。
    """
    # AdamW 的余弦调度使用总轮次计算学习率，改变轮次上限也会改变学习率。
    # 当前 SGD 根据绝对轮次衰减学习率，适合单独比较训练上限。
    if base_settings.get("optimizer") is not None or settings.get("optimizer") is not None:
        raise ValueError("训练轮次预算对照需要沿用 SGD，AdamW 的余弦调度依赖 max_epochs")

    base_training = base_settings["training"].copy()
    training = settings["training"].copy()
    base_max_epochs = base_training.pop("max_epochs", None)
    max_epochs = training.pop("max_epochs", None)
    for epochs in (base_max_epochs, max_epochs):
        if type(epochs) is not int or epochs < 1:
            raise ValueError("两组训练都需要记录正整数 max_epochs")
    if base_max_epochs == max_epochs:
        raise ValueError("两组 ViT 的设置没有发生声明的改动：training.max_epochs")
    if base_training != training:
        raise ValueError("训练轮次预算对照只允许改变 training.max_epochs")
    return base_max_epochs, max_epochs


def _best_at_common_budget(history: list[dict[str, str]], epoch_limit: int, run_dir: Path) -> dict:
    """读取同一轮次范围内的最佳验证成绩，同分时沿用最早的轮次。
    Args:
        history (list[dict[str, str]]): 逐轮训练日志。
        epoch_limit (int): 共同比较的轮次上限。
        run_dir (Path): 当前运行目录，用于报错定位。
    Returns:
        dict: 最佳轮次、验证成绩及对应耗时。
    """
    best_accuracy = -1.0
    best_epoch = 0
    for epoch, row in enumerate(history[:epoch_limit], start=1):
        if int(row["epoch"]) != epoch:
            raise ValueError(f"训练日志的轮次需要从 1 开始并连续排列：{run_dir}")
        accuracy = float(row["validation_accuracy"])
        if not 0 <= accuracy <= 1:
            raise ValueError(f"日志中的验证准确率超出范围：{run_dir}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
    correct = round(best_accuracy * EVALUATION_IMAGE_COUNT)
    result = {"best_epoch": best_epoch, "correct": correct, "accuracy": best_accuracy}
    return result


def compare_validation(baseline_run: Path, candidate_run: Path, *, change: str = "architecture") -> dict:
    """在固定划分和种子内，比较一项结构或训练设置改动的验证表现。

    Args:
        baseline_run (Path): 用作基线的 ViT 归档。
        candidate_run (Path): 用于对照的 ViT 归档，只需完成训练。
        change (str): 允许变化的条件，取 architecture、translation、affine、optimizer 或 training_budget。

    Returns:
        dict: 两份验证摘要及正确数与准确率变化。轮次预算对照还报告相同轮次范围的成绩。

    Raises:
        ValueError: 声明的改动不受支持，或固定的对照条件不同。
    """
    if change not in VALIDATION_CHANGES:
        raise ValueError(f"未知的实验改动：{change}")
    base_settings, baseline, baseline_history = _read_validation(baseline_run, VIT_ARCHITECTURES)
    settings, candidate, candidate_history = _read_validation(candidate_run, VIT_ARCHITECTURES)
    if change != "architecture" and baseline["architecture"] != candidate["architecture"]:
        raise ValueError("对照训练方案时，两组 ViT 的架构需要一致")
    changed_setting = change
    if change == "translation":
        changed_setting = "augmentation"
    declared_recipe = change in ("translation", "affine", "optimizer")
    if declared_recipe and settings.get(changed_setting) == base_settings.get(changed_setting):
        raise ValueError(f"两组 ViT 的设置没有发生声明的改动：{changed_setting}")
    if change == "training_budget":
        base_max_epochs, max_epochs = _check_training_budget(base_settings, settings)
        changed_setting = "training"
    # 两个字典中任一方新设的字段都参与核对，兼容不含这些字段的旧归档。
    for name in sorted(base_settings.keys() | settings.keys()):
        if name == changed_setting:
            continue
        if settings.get(name) != base_settings.get(name):
            raise ValueError(f"两组 ViT 的对照条件不一致：{name}")
    base = baseline["validation"]
    current = candidate["validation"]
    result = {
        "baseline": baseline,
        "candidate": candidate,
        "correct_difference": current["correct"] - base["correct"],
        "validation_accuracy_points": 100 * (current["accuracy"] - base["accuracy"]),
    }
    if change == "training_budget":
        if len(baseline_history) > base_max_epochs or len(candidate_history) > max_epochs:
            raise ValueError("日志已完成轮次超过了 training.max_epochs")
        common_epochs = min(len(baseline_history), len(candidate_history))
        baseline_at_common_epochs = _best_at_common_budget(baseline_history, common_epochs, baseline_run)
        candidate_at_common_epochs = _best_at_common_budget(candidate_history, common_epochs, candidate_run)
        result["training_budget"] = {
            "baseline_max_epochs": base_max_epochs,
            "candidate_max_epochs": max_epochs,
            "common_completed_epochs": common_epochs,
            "baseline_at_common_epochs": baseline_at_common_epochs,
            "candidate_at_common_epochs": candidate_at_common_epochs,
        }
    return result


def _read_run(run_dir: Path, architectures: tuple[str, ...]) -> tuple[dict, dict, list[dict]]:
    """追加正式测试结果，并核对测试是否使用验证选中的同一轮权重。

    Args:
        run_dir (Path): 已执行 evaluate 的闭集归档。
        architectures (tuple[str, ...]): 此次对照允许的骨干布局。

    Returns:
        tuple[dict, dict, list[dict]]: 对照设置、完整运行摘要和逐图预测。

    Raises:
        ValueError: 测试使用的协议、骨干、最佳轮次或样本数与归档不一致。
    """
    settings, summary, _ = _read_validation(run_dir, architectures)
    test_record = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    predictions = json.loads((run_dir / "predictions.json").read_text(encoding="utf-8"))
    if test_record["protocol"] != PROTOCOL or predictions["protocol"] != PROTOCOL:
        raise ValueError(f"需要任务 4 方式 2 的测试归档：{run_dir}")
    if test_record["architecture"] != summary["architecture"] or test_record["embedding_dim"] != 128:
        raise ValueError(f"测试归档的骨干与配置不符：{run_dir}")
    if test_record["num_classes"] != NUM_CLASSES or test_record["completed_epochs"] != summary["completed_epochs"]:
        raise ValueError(f"测试归档的类别数或总轮数不符：{run_dir}")
    if test_record["best_epoch"] != summary["best_epoch"]:
        raise ValueError(f"测试使用的轮次与最佳验证轮次不一致：{run_dir}")
    if not isclose(test_record["validation_accuracy"], summary["validation"]["accuracy"]):
        raise ValueError(f"测试归档与验证归档的最佳准确率不一致：{run_dir}")
    summary["test"] = _read_classification_metrics(test_record, run_dir / "metrics.json")
    summary["training_seconds"] = test_record["training_seconds"]
    summary["decision_seconds"] = test_record["decision_seconds"]
    summary["timing_conditions"]["evaluation_device"] = test_record["evaluation_device"]
    trials = predictions["trials"]
    if len(trials) != EVALUATION_IMAGE_COUNT:
        raise ValueError(f"测试预测必须包含 6,492 张图像：{run_dir}")
    return settings, summary, trials


def _compare_predictions(cnn_trials: list[dict], transformer_trials: list[dict]) -> Counter:
    """按图像路径及真实类别对齐，统计两种模型的正确和错误组合。

    Args:
        cnn_trials (list[dict]): CNN 在固定闭集测试样本上的预测。
        transformer_trials (list[dict]): ViT 在相同顺序的测试样本上的预测。

    Returns:
        Counter: 以 (CNN 是否正确, ViT 是否正确) 为键的样本计数。

    Raises:
        ValueError: 两组记录长度、图像路径或真实类别不一致，或测试路径重复。
    """
    outcomes = Counter()
    seen_paths = set()
    for cnn_trial, transformer_trial in zip(cnn_trials, transformer_trials, strict=True):
        image_path = cnn_trial["image_path"]
        if (
            image_path != transformer_trial["image_path"]
            or cnn_trial["target"] != transformer_trial["target"]
            or cnn_trial["target_class"] != transformer_trial["target_class"]
            or image_path in seen_paths
        ):
            raise ValueError(f"测试图像或真实类别无法逐项对齐：{image_path}")
        seen_paths.add(image_path)
        cnn_correct = cnn_trial["prediction"] == cnn_trial["target"]
        transformer_correct = transformer_trial["prediction"] == transformer_trial["target"]
        outcomes[cnn_correct, transformer_correct] += 1
    return outcomes


def compare_runs(cnn_run: Path, transformer_run: Path) -> dict:
    """比较相同划分和训练预算的两份已评估闭集运行。

    Args:
        cnn_run (Path): spatial28 CNN 的闭集运行目录。
        transformer_run (Path): 原始 ViT 或结构对照组的闭集运行目录。

    Returns:
        dict: 两组指标、ViT 相对 CNN 的变化、逐样本正确性对照和记录的计时条件。

    Raises:
        ValueError: 两组的训练设置、数据划分或逐图预测与对照要求不符。
    """
    cnn_settings, cnn, cnn_trials = _read_run(cnn_run, ("spatial28",))
    transformer_settings, transformer, transformer_trials = _read_run(transformer_run, VIT_ARCHITECTURES)
    # backbone 是实验变量。先核对训练条件，再按同一张测试图的判定比较差异。
    for name in sorted(cnn_settings.keys() | transformer_settings.keys()):
        if cnn_settings.get(name) != transformer_settings.get(name):
            raise ValueError(f"CNN 与 Transformer 的对照条件不一致：{name}")

    outcomes = _compare_predictions(cnn_trials, transformer_trials)
    both_correct = outcomes[True, True]
    fixed = outcomes[False, True]
    regressed = outcomes[True, False]
    if both_correct + regressed != cnn["test"]["correct"]:
        raise ValueError(f"CNN 的逐图像统计与测试正确数不一致：{cnn_run}")
    if both_correct + fixed != transformer["test"]["correct"]:
        raise ValueError(f"Transformer 的逐图像统计与测试正确数不一致：{transformer_run}")

    validation_gain = transformer["validation"]["accuracy"] - cnn["validation"]["accuracy"]
    test_gain = transformer["test"]["accuracy"] - cnn["test"]["accuracy"]
    comparison = {
        "protocol": PROTOCOL,
        "matched_settings": cnn_settings,
        # 这里只核对归档记录的设备类型、框架版本和线程数。
        "recorded_timing_conditions_match": cnn["timing_conditions"] == transformer["timing_conditions"],
        "cnn": cnn,
        "transformer": transformer,
        "transformer_minus_cnn": {
            "validation_accuracy_points": 100 * validation_gain,
            "test_accuracy_points": 100 * test_gain,
            "validation_cross_entropy": transformer["validation"]["cross_entropy"] - cnn["validation"]["cross_entropy"],
            "test_cross_entropy": transformer["test"]["cross_entropy"] - cnn["test"]["cross_entropy"],
            "parameter_count": transformer["parameter_count"] - cnn["parameter_count"],
        },
        "paired_test": {
            "both_correct": both_correct,
            "both_incorrect": outcomes[False, False],
            "cnn_wrong_transformer_correct": fixed,
            "cnn_correct_transformer_wrong": regressed,
        },
    }
    return comparison
