"""汇总三元组间隔和采样策略的归档实验。"""

from itertools import accumulate
from math import ceil
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from ..common.prediction_statistics import compare_runs
from .archive import Run
from .style import BLUE, GREEN, GREY, ORANGE, WIDTH, save_figure


SEEDS = (42, 43, 44)
SAMPLING_SEEDS = SEEDS[:2]
MARGINS = (0.1, 0.2, 0.5, 0.75)
PAIRED_MARGINS = (0.2, 0.5)
STRATEGIES = {
    "A": ("fixed_random", "A  Fixed random", GREY, ":"),
    "B": ("epoch_random", "B  Resampled", BLUE, "--"),
    "C": ("semi_hard", "C  Semi-hard", ORANGE, "-"),
}
SEED_STYLES = {
    42: (BLUE, "o"),
    43: (ORANGE, "s"),
    44: (GREEN, "^"),
}


def _collect_triplet_runs(runs: dict[str, Run]) -> dict[tuple[int, str, float], Run]:
    """以训练配置识别正式结果，避免按目录名推断实验设置。
    Args:
        runs (dict[str, Run]): 运行记录字典。
    Returns:
        dict[tuple[int, str, float], Run]: 以 (种子, 采样策略, 间隔) 为键的三元组运行记录。
    """
    triplet_runs = {}
    for run in runs.values():
        training = run.config.get("training", {})
        seed = run.config.get("seed")
        margin = run.config.get("margin")
        if (
            run.config.get("architecture") != "spatial28"
            or training.get("train_triplets") != 30_000
            or training.get("affine_copies") != 0
            or seed not in SEEDS
            or margin not in MARGINS
            or not run.metrics
            or not run.validation
            or not run.history
        ):
            continue
        sampling = training.get("sampling", "fixed_random")
        key = (seed, sampling, margin)
        if key in triplet_runs:
            raise ValueError(f"任务 3 实验归档重复：{triplet_runs[key].key}、{run.key}")
        triplet_runs[key] = run
    return triplet_runs


def _accuracy_curve(run: Run) -> tuple[list[int], list[float]]:
    """读取逐轮 20-way 验证结果。
    Args:
        run (Run): 运行记录。
    Returns:
        tuple[list[int], list[float]]: 轮次列表和对应的验证准确率列表。
    """
    epochs = [int(row["epoch"]) for row in run.history]
    accuracy = [float(row["validation_one_shot_accuracy"]) for row in run.history]
    return epochs, accuracy


def _elapsed_seconds(run: Run) -> list[float]:
    """累计各轮日志中的完整耗时，含采样、训练与验证。
    Args:
        run (Run): 运行记录。
    Returns:
        list[float]: 逐轮累计耗时（秒）。
    """
    epoch_seconds = [float(row["seconds"]) for row in run.history]
    elapsed_seconds = list(accumulate(epoch_seconds))
    return elapsed_seconds


def _summary(run: Run) -> dict:
    """对齐归档中的验证最优轮、测试结果和逐轮成本。
    Args:
        run (Run): 运行记录。
    Returns:
        dict: 归档中验证最优轮次、测试结果和逐轮成本。
    """
    epochs, validation_accuracy = _accuracy_curve(run)
    seconds = _elapsed_seconds(run)
    best_epoch = int(run.validation["best_epoch"])
    best_position = epochs.index(best_epoch)
    settings = run.config["training"]
    batches_per_epoch = ceil(settings["train_triplets"] / settings["batch_size"])
    summary = {
        "run": run.key,
        "validation_correct": run.validation["correct"],
        "validation_total": run.validation["trial_count"],
        "validation_accuracy": validation_accuracy[best_position],
        "test_correct": run.metrics["correct"],
        "test_total": run.metrics["trial_count"],
        "test_accuracy": run.metrics["one_shot_accuracy"],
        "best_epoch": best_epoch,
        "completed_epochs": epochs[-1],
        "batches_at_best": best_epoch * batches_per_epoch,
        "seconds_at_best": seconds[best_position],
        "seconds_total": seconds[-1],
        "median_seconds_per_epoch": median(float(row["seconds"]) for row in run.history),
        "final_validation_accuracy": validation_accuracy[-1],
        "best_validation_active_fraction": float(run.history[best_position]["validation_active_triplet_fraction"]),
    }
    return summary


def _plot_margin_grid(margin_runs: dict[int, dict[float, dict]], output_dir: Path) -> None:
    """绘制三个种子共有的间隔对照和覆盖种子较少的补充观测。
    Args:
        margin_runs (dict[int, dict[float, dict]]): 以种子和间隔为键的运行摘要。
        output_dir (Path): 输出目录。
    """
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True)
    for axis, title, field in zip(
        axes, ("(a) Validation", "(b) Lake test"), ("validation_accuracy", "test_accuracy"), strict=True,
    ):
        for seed, seed_runs in margin_runs.items():
            color, marker = SEED_STYLES[seed]
            margins = sorted(seed_runs)
            accuracy = [100 * seed_runs[margin][field] for margin in margins]
            axis.plot(margins, accuracy, color=color, linestyle=":", linewidth=1.05)
            accuracy_pair = [100 * seed_runs[margin][field] for margin in PAIRED_MARGINS]
            axis.plot(PAIRED_MARGINS, accuracy_pair, color=color, linewidth=1.4)
            axis.plot(margins, accuracy, color=color, marker=marker, linestyle="none", label=f"Seed {seed}")
        axis.set(title=title, xlabel="Triplet margin")
        axis.set_xticks(MARGINS, [f"{margin:g}" for margin in MARGINS])
        axis.grid(axis="y")
    axes[0].set_ylabel("20-way accuracy (%)")
    axes[1].legend(loc="lower right", frameon=False)
    figure.tight_layout()
    save_figure(figure, output_dir, "fig08_task3_margin_grid")


def _plot_sampling_learning(sampling_runs: dict[int, dict[str, Run]], output_dir: Path) -> None:
    """并列展示逐轮准确率和已有检查点在相同时间预算下的表现。
    Args:
        sampling_runs (dict[int, dict[str, Run]]): 以种子和采样策略为键的运行记录。
        output_dir (Path): 输出目录。
    """
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.75), sharey="row")
    for column, (seed, seed_runs) in enumerate(sampling_runs.items()):
        epoch_axis = axes[0, column]
        time_axis = axes[1, column]
        for group, run in seed_runs.items():
            _, label, color, line_style = STRATEGIES[group]
            epochs, accuracy = _accuracy_curve(run)
            percent = [100 * value for value in accuracy]
            epoch_axis.plot(epochs, percent, color=color, linestyle=line_style, label=label)
            best_position = epochs.index(run.validation["best_epoch"])
            epoch_axis.plot(epochs[best_position], percent[best_position], color=color, marker="o", ms=3.5)
            if group == "A":
                continue
            minutes = [seconds / 60 for seconds in _elapsed_seconds(run)]
            time_axis.step(minutes, list(accumulate(percent, max)), where="post", color=color, linestyle=line_style)
        epoch_axis.set(title=f"Seed {seed}", xlabel="Completed epoch", xlim=(0, 66))
        epoch_axis.set_xticks((0, 15, 30, 45, 60))
        threshold = time_axis.axhline(100 * 250 / 320, color="#777777", linestyle="-.", linewidth=0.85)
        time_axis.set(xlabel="Cumulative time (min)", xlim=(0, 19))
        time_axis.set_xticks(range(0, 19, 3))
    axes[0, 0].set_ylabel("Validation accuracy (%)")
    axes[1, 0].set_ylabel("Best validation (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(threshold)
    labels.append("250/320")
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncols=4, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(figure, output_dir, "fig09_task3_sampling_learning")


def _plot_mining_diagnostics(sampling_runs: dict[int, dict[str, Run]], output_dir: Path) -> None:
    """区分轮末固定训练探针与轮初挖掘尝试的分母。
    Args:
        sampling_runs (dict[int, dict[str, Run]]): 以种子和采样策略为键的运行记录。
        output_dir (Path): 输出目录。
    """
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.55), sharey="row", sharex="col")
    warmup_color = "#EEEEEE"
    for column, (seed, seed_runs) in enumerate(sampling_runs.items()):
        probe_axis = axes[0, column]
        match_axis = axes[1, column]
        for group in ("B", "C"):
            run = seed_runs[group]
            _, label, color, line_style = STRATEGIES[group]
            epochs = [int(row["epoch"]) for row in run.history]
            active = [100 * float(row["train_probe_active_triplet_fraction"]) for row in run.history]
            probe_axis.plot(epochs, active, color=color, linestyle=line_style, label=label)
        mined = [row for row in seed_runs["C"].history if int(row["mining_requested"])]
        mining_epochs = [int(row["epoch"]) for row in mined]
        match = [100 * int(row["mining_matched"]) / int(row["mining_requested"]) for row in mined]
        match_axis.plot(mining_epochs, match, color=STRATEGIES["C"][2])
        probe_axis.set(title=f"Seed {seed}", ylim=(0, 35))
        match_axis.set(xlabel="Completed epoch", xlim=(0, 66), ylim=(0, 100))
        match_axis.set_xticks((0, 15, 30, 45, 60))
        for axis in (probe_axis, match_axis):
            axis.axvspan(0, mining_epochs[0] - 0.5, color=warmup_color, zorder=0)
    axes[0, 0].set_ylabel("Training probe active (%)")
    axes[1, 0].set_ylabel("Mining attempts matched (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor=warmup_color, edgecolor="#BBBBBB"))
    labels.append("Warm-up")
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncols=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(figure, output_dir, "fig10_task3_mining_diagnostics")


def _budget_summary(run: Run, target_correct: int, epoch_limit: int) -> dict:
    """记录等准确率门槛和等轮数比较。
    Args:
        run (Run): 运行记录。
        target_correct (int): 目标正确数。
        epoch_limit (int): 轮数上限。
    Returns:
        dict: 首次达到目标正确数的轮次、耗时和正确数，以及在轮数上限内的最佳正确数。
    """
    epochs, accuracy = _accuracy_curve(run)
    seconds = _elapsed_seconds(run)
    total = run.validation["trial_count"]
    trials_correct = [round(fraction * total) for fraction in accuracy]
    first = next(
        ({"epoch": epoch, "seconds": elapsed, "correct": correct}
         for epoch, elapsed, correct in zip(epochs, seconds, trials_correct, strict=True)
         if correct >= target_correct),
        None,
    )
    result = {
        "first_target": first,
        "best_correct_by_epoch_limit": max(
            correct for epoch, correct in zip(epochs, trials_correct, strict=True) if epoch <= epoch_limit
        ),
    }
    return result


def _mining_summary(run: Run) -> dict:
    """概括半困难组的命中率、探针活跃率与采样开销。
    Args:
        run (Run): 运行记录。
    Returns:
        dict: 首次挖掘轮次、首次命中率、末轮命中率、整体命中率和采样耗时中位数。
    """
    mined = [row for row in run.history if int(row["mining_requested"])]
    matched = [int(row["mining_matched"]) for row in mined]
    requested = [int(row["mining_requested"]) for row in mined]
    rates = [hit / total for hit, total in zip(matched, requested, strict=True)]
    result = {
        "first_mining_epoch": int(mined[0]["epoch"]),
        "first_match_fraction": rates[0],
        "last_match_fraction": rates[-1],
        "overall_match_fraction": sum(matched) / sum(requested),
        "median_sampling_seconds": median(float(row["sampling_seconds"]) for row in mined),
    }
    return result


def render(runs: dict[str, Run], output_dir: Path) -> dict:
    """绘制任务 3 图件，返回报告需要的验证、测试和预算比较数据。
    Args:
        runs (dict[str, Run]): 运行记录字典。
        output_dir (Path): 输出目录。
    Returns:
        dict: 任务 3 的验证、测试和预算比较数据。
    """
    triplet_runs = _collect_triplet_runs(runs)
    margin_sources = {
        seed: {
            margin: triplet_runs[seed, "fixed_random", margin]
            for margin in MARGINS
            if (seed, "fixed_random", margin) in triplet_runs
        }
        for seed in SEEDS
    }
    margin_runs = {
        seed: {margin: _summary(run) for margin, run in seed_runs.items()}
        for seed, seed_runs in margin_sources.items()
    }
    sampling_runs = {
        seed: {group: triplet_runs[seed, style[0], 0.5] for group, style in STRATEGIES.items()}
        for seed in SAMPLING_SEEDS
    }

    _plot_margin_grid(margin_runs, output_dir)
    _plot_sampling_learning(sampling_runs, output_dir)
    _plot_mining_diagnostics(sampling_runs, output_dir)

    target_correct = 250
    epoch_limit = 20
    sampling = {}
    for seed, seed_runs in sampling_runs.items():
        sampling[str(seed)] = {
            "runs": {group: _summary(run) for group, run in seed_runs.items()},
            "budget": {
                group: _budget_summary(run, target_correct, epoch_limit) for group, run in seed_runs.items()
            },
            "mining": _mining_summary(seed_runs["C"]),
            "paired_test": {
                f"{first}_to_{second}": compare_runs(seed_runs[first].path, seed_runs[second].path)
                for first, second in (("A", "B"), ("A", "C"), ("B", "C"))
            },
        }
    result = {
        "margin_runs": {
            str(seed): {f"{margin:g}": result for margin, result in seed_runs.items()}
            for seed, seed_runs in margin_runs.items()
        },
        "paired_margin_test": {
            str(seed): compare_runs(seed_runs[0.2].path, seed_runs[0.5].path)
            for seed, seed_runs in margin_sources.items()
        },
        "sampling_budget_target_correct": target_correct,
        "sampling_budget_epoch_limit": epoch_limit,
        "sampling": sampling,
    }
    return result
