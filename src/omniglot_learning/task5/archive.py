"""发现真实运行归档，生成可追溯的实验清单。"""

import csv
from dataclasses import dataclass
import json
from os import walk
from pathlib import Path
from statistics import median

from ..common.prediction_statistics import read_trials


def read_json(path: Path) -> dict:
    """读取 UTF-8 JSON，允许旧归档缺少可选文件。
    
    Args:
        path (Path): JSON 文件的路径。

    Returns:
        dict: JSON 文件的内容。
    """
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    return values


@dataclass(frozen=True)
class Run:
    """一份本地运行记录，键相对于归档根目录。逐题文件按需加载。"""

    path: Path
    key: str
    config: dict
    environment: dict
    metrics: dict
    validation: dict
    split: dict
    history: list[dict[str, str]]

    def read_predictions(self) -> dict:
        """读取逐题分数、预测类别和正确类别。
        Returns:
            dict: 逐题预测结果。
        """
        predictions = read_json(self.path / "predictions.json")
        return predictions


def load_runs(runs_dir: Path) -> dict[str, Run]:
    """递归加载训练归档和仅含复评指标的归档，按相对路径排序。
    
    Args:
        runs_dir (Path): 运行归档的根目录。

    Returns:
        dict[str, Run]: 加载的运行记录。
    """
    directories = []
    markers = {"config.json", "metrics.json", "history.csv"}
    for folder, subdirectories, filenames in walk(runs_dir):
        directory = Path(folder)
        # 新批次由 --runs-dir 单独选择，避免混入历史报告、形成重复试验。
        if directory == runs_dir and "reproduction" in subdirectories:
            subdirectories.remove("reproduction")
        if markers.intersection(filenames):
            directories.append(directory)
    if not directories:
        raise ValueError(f"未在 {runs_dir} 找到运行归档")

    runs = {}
    for directory in sorted(directories):
        key = directory.relative_to(runs_dir).as_posix()
        history = []
        history_path = directory / "history.csv"
        if history_path.is_file():
            with history_path.open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
        runs[key] = Run(
            path=directory,
            key=key,
            config=read_json(directory / "config.json"),
            environment=read_json(directory / "environment.json"),
            metrics=read_json(directory / "metrics.json"),
            validation=read_json(directory / "validation.json"),
            split=read_json(directory / "split.json"),
            history=history,
        )
    return runs


def task_name(run: Run) -> str:
    """识别课程任务，兼容复测、评估和移入的历史目录。
    
    Args:
        run (Run): 运行记录。

    Returns:
        str: 课程任务名称。
    """
    if run.key.startswith("task-t/"):
        return "Transformer"
    for number in range(1, 5):
        task = f"task{number}"
        for part in run.key.split("/"):
            if part.startswith(task):
                return task
    if run.key.startswith("course-seed-repeat/fixed-euclidean/"):
        return "task2"
    if "verification_pairs" in run.metrics:
        return "task1"
    return "unclassified"


def inventory_row(run: Run) -> dict:
    """记录协议、预算、指标、设备和逐轮耗时。缺失字段在 CSV 中留空。
    
    Args:
        run (Run): 运行记录。

    Returns:
        dict: 记录的字段和值。
    """
    training = run.config.get("training", {})
    metrics = run.metrics
    shape = run.split.get("image_shape", [])
    accuracy = metrics.get("one_shot_accuracy", metrics.get("accuracy"))
    split = run.split.get("splits", {})
    base_count = training.get("train_pairs", training.get("train_triplets"))
    effective_count = None
    if base_count is not None:
        effective_count = base_count * (1 + training.get("affine_copies", 0))
    times = []
    for row in run.history:
        if row.get("seconds"):
            times.append(float(row["seconds"]))

    status = "evaluated"
    if not run.config:
        status = "evaluation-only"
    elif not metrics:
        status = "history-only"

    protocol = run.config.get("protocol", "")
    if not protocol and "one_shot_accuracy" in metrics:
        protocol = "one-shot"
    validation_accuracy = metrics.get("validation_one_shot_accuracy", metrics.get("validation_accuracy"))
    if times:
        median_seconds = median(times)
        total_seconds = sum(times)
    else:
        median_seconds = None
        total_seconds = None
    result = {
        "archive": run.key,
        "task": task_name(run),
        "status": status,
        "protocol": protocol,
        "seed": run.config.get("seed"),
        "image_shape": "x".join(str(dimension) for dimension in shape),
        "fingerprint": run.split.get("sha256"),
        "architecture": run.config.get("architecture", metrics.get("architecture")),
        "train_device": run.environment.get("device"),
        "train_precision": run.environment.get("training_precision"),
        "eval_device": metrics.get("evaluation_device"),
        "parameters": run.environment.get("parameter_count"),
        "batch_size": training.get("batch_size"),
        "train_images": split.get("train", {}).get("image_count"),
        "base_pairs_or_triplets": base_count,
        "effective_pairs_or_triplets": effective_count,
        "affine_copies": training.get("affine_copies"),
        "margin": run.config.get("margin"),
        "distance_metric": metrics.get("distance_metric"),
        "sampling": training.get("sampling"),
        "train_cross_drawer_negatives": run.config.get("train_cross_drawer_negatives"),
        "weight_decay": training.get("weight_decay"),
        "best_epoch": metrics.get("best_epoch", run.validation.get("best_epoch")),
        "epochs_in_history": len(run.history),
        "stop_reason": metrics.get("stop_reason"),
        "validation_accuracy": validation_accuracy,
        "test_correct": metrics.get("correct"),
        "test_count": metrics.get("trial_count"),
        "test_accuracy": accuracy,
        "verification_accuracy": metrics.get("verification_accuracy"),
        "test_pair_contrastive_loss": metrics.get("test_pair_contrastive_loss"),
        "test_cross_entropy": metrics.get("cross_entropy"),
        "median_epoch_seconds": median_seconds,
        "sum_epoch_seconds": total_seconds,
        "decision_seconds": metrics.get("decision_seconds"),
        "predictions_available": (run.path / "predictions.json").is_file(),
    }
    return result


def write_inventory(runs: dict[str, Run], output_dir: Path) -> dict:
    """复核全部可用逐题归档并写出完整实验清单。
    
    Args:
        runs (dict[str, Run]): 加载的运行记录。
        output_dir (Path): 输出目录。

    Returns:
        dict: 写入的归档数量和验证的预测数量。
    """
    rows = []
    verified_predictions = 0
    verified_trials = 0
    for run in runs.values():
        row = inventory_row(run)
        rows.append(row)
        if row["predictions_available"]:
            _, trials = read_trials(run.path)
            verified_predictions += 1
            verified_trials += len(trials)

    path = output_dir / "run_inventory.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "archive_count": len(rows),
        "verified_prediction_archives": verified_predictions,
        "verified_prediction_rows": verified_trials,
    }
    return summary
