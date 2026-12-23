"""对照任务 1 复现结果及任务 2 间隔、配对和输入布局实验。"""

from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from ..common.prediction_statistics import compare_runs, wilson_interval
from .archive import Run, read_json
from .style import WIDTH, save_figure


BLUE = "#27659c"
ORANGE = "#b35d18"
TEAL = "#217d74"
PURPLE = "#765490"
GREY = "#747474"

KOCH_VERIFICATION = (
    (30000, 90.61, 91.90),
    (90000, 91.54, 93.15),
    (150000, 91.63, 93.42),
)
MARGINS = (0.5, 1.0, 1.5)
SEEDS = (42, 43, 44)
POOLS = ((30000, 0), (30000, 2), (90000, 0))
POOL_SCHEMES = ("30k", "30k_affine", "90k")
POOL_LABELS = ("30k, no affine", "30k + 2 affine copies", "90k, no affine")
POOL_STYLES = ((BLUE, "-", "o"), (ORANGE, "--", "s"), (TEAL, "-.", "^"))
SEED_STYLES = ((BLUE, "o", "--"), (ORANGE, "s", "-."), (TEAL, "^", ":"))


def _pool(run: Run) -> tuple[int, int]:
    """读取每轮的原始图像对数量，以及每对的额外增强副本数。
    Args:
        run (Run): 运行记录。
    Returns:
        tuple[int, int]: 原始图像对数量和额外增强副本数。
    """
    training = run.config["training"]
    base_pairs = training["train_pairs"]
    affine_copies = training["affine_copies"]
    return base_pairs, affine_copies


def _effective_pairs(run: Run) -> int:
    """汇总原始与增强配对数量，同一轮训练各读一次。
    Args:
        run (Run): 运行记录。
    Returns:
        int: 有效的图像对数量。
    """
    count, copies = _pool(run)
    effective_pairs = count * (1 + copies)
    return effective_pairs


def _batches_per_epoch(run: Run) -> int:
    """计数完整批次和最后一个不足批次。AMP 有时会跳过参数更新。
    Args:
        run (Run): 运行记录。
    Returns:
        int: 每轮的批次数量。
    """
    batch_size = run.config["training"]["batch_size"]
    batches = ceil(_effective_pairs(run) / batch_size)
    return batches


def _score_l2(run: Run) -> float:
    """以论文的 L2 系数口径读取评分层正则项。
    Args:
        run (Run): 运行记录。
    Returns:
        float: L2 正则项的系数。
    """
    score = run.config.get("layers", {}).get("similarity_layer", {})
    if score.get("l2_penalty") is not None:
        coefficient = score["l2_penalty"]
    else:
        coefficient = run.config["training"]["weight_decay"] / 2
    return coefficient


def _seconds_per_epoch(run: Run) -> float:
    """返回逐轮训练加验证耗时的中位数。
    Args:
        run (Run): 运行记录。
    Returns:
        float: 每轮的平均耗时（秒）。
    """
    seconds = median(float(row["seconds"]) for row in run.history)
    return seconds


def _one_shot_validation(run: Run) -> float:
    """将最佳轮验证准确率转为百分比。
    Args:
        run (Run): 运行记录。
    Returns:
        float: 验证准确率（百分比）。
    """
    accuracy = 100 * run.metrics["validation_one_shot_accuracy"]
    return accuracy


def _one_shot_test(run: Run) -> float:
    """将正式测试准确率转为百分比。
    Args:
        run (Run): 运行记录。
    Returns:
        float: 测试准确率（百分比）。
    """
    accuracy = 100 * run.metrics["one_shot_accuracy"]
    return accuracy


def _run_summary(run: Run) -> dict:
    """从配置与日志提取训练预算、最佳轮次和正式测试结果。
    Args:
        run (Run): 运行记录。
    Returns:
        dict: 运行摘要。
    """
    training = run.config["training"]
    epochs = len(run.history)
    best_epoch = run.metrics.get("best_epoch")
    throughput = [
        float(row["train_pairs_per_second"])
        for row in run.history
        if row.get("train_pairs_per_second")
    ]
    batches_per_epoch = _batches_per_epoch(run)
    batches_to_best = None
    if best_epoch:
        batches_to_best = best_epoch * batches_per_epoch
    median_seconds = None
    total_seconds = None
    if epochs:
        median_seconds = _seconds_per_epoch(run)
        total_seconds = sum(float(row["seconds"]) for row in run.history)
    median_throughput = None
    if throughput:
        median_throughput = median(throughput)
    validation_pct = None
    test_pct = None
    if run.metrics:
        validation_pct = _one_shot_validation(run)
        test_pct = _one_shot_test(run)
    summary = {
        "run": run.key,
        "seed": run.config["seed"],
        "architecture": run.config["architecture"],
        "training_device": run.environment.get("device"),
        "training_precision": run.environment.get("training_precision", "fp32"),
        "evaluation_device": run.metrics.get("evaluation_device"),
        "train_pairs_per_epoch": training["train_pairs"],
        "affine_copies": training["affine_copies"],
        "effective_train_pairs_per_epoch": _effective_pairs(run),
        "batches_per_epoch": batches_per_epoch,
        "completed_epochs": epochs,
        "best_epoch": best_epoch,
        "batches_to_best_epoch": batches_to_best,
        "median_epoch_seconds": median_seconds,
        "total_epoch_seconds": total_seconds,
        "median_train_pairs_per_second": median_throughput,
        "validation_one_shot_pct": validation_pct,
        "test_one_shot_pct": test_pct,
        "test_correct": run.metrics.get("correct"),
        "test_trial_count": run.metrics.get("trial_count"),
        "sha256": run.split.get("sha256"),
    }
    if "margin" in run.config:
        summary.update({
            "margin": run.config["margin"],
            "train_cross_drawer_negatives": run.config.get("train_cross_drawer_negatives", False),
            "validation_correct": run.validation.get("correct"),
            "validation_trial_count": run.validation.get("trial_count"),
            "validation_metrics_by_distance": run.validation.get("metrics_by_distance", {}),
            "selected_distance": run.metrics.get("distance_metric"),
            "test_pair_contrastive_loss": run.metrics.get("test_pair_contrastive_loss"),
        })
    else:
        verification_pct = None
        if run.metrics:
            verification_pct = 100 * run.metrics["verification_accuracy"]
        summary.update({
            "score_l2_penalty": _score_l2(run),
            "momentum_update": run.environment.get("momentum_update"),
            "test_verification_pct": verification_pct,
            "test_verification_pair_count": run.metrics.get("verification_pairs"),
        })
    if run.metrics:
        summary["test_one_shot_wilson_95"] = wilson_interval(
            run.metrics["correct"], run.metrics["trial_count"],
        )
    return summary


def _task1_recipes(runs: list[Run]) -> list[tuple[str, Run, str, str]]:
    """按输入尺寸与配对预算选择报告中对照的配方。
    Args:
        runs (list[Run]): 运行记录列表。
    Returns:
        list[tuple[str, Run, str, str]]: 选定的配方列表。
    """
    recipes = []
    for run in runs:
        if not run.metrics or run.config.get("seed") != 42:
            continue
        base, copies = _pool(run)
        architecture = run.config["architecture"]
        if architecture == "spatial28" and base == 90000 and copies in {0, 8}:
            if copies:
                order, label, color, line = 6, "28 px, 90k + 8 affine", ORANGE, "--"
            else:
                order, label, color, line = 5, "28 px, 90k", BLUE, "-"
        elif architecture != "paper105":
            continue
        elif not run.config.get("amp"):
            momentum = run.environment.get("momentum_update")
            if (base, copies) != (90000, 0) or momentum == "parameter_update_velocity":
                continue
            order, label, color, line = 4, "105 px, 90k (FP32, old SGD)", GREY, ":"
        elif (base, copies) == (30000, 2):
            order, label, color, line = 2, "105 px, 30k + 2 affine", TEAL, "-."
        elif (base, copies) == (90000, 0):
            order, label, color, line = 3, "105 px, 90k (AMP)", BLUE, "-"
        elif (base, copies) != (30000, 0):
            continue
        elif _score_l2(run) > run.config["training"]["weight_decay"] / 2:
            order, label, color, line = 1, "105 px, 30k (higher L2)", ORANGE, "--"
        else:
            order, label, color, line = 0, "105 px, 30k (AMP)", PURPLE, "-"
        recipes.append((order, label, run, color, line))
    recipes.sort(key=lambda recipe: (recipe[0], recipe[2].key))
    ordered = []
    for _, label, run, color, line in recipes:
        ordered.append((label, run, color, line))
    return ordered


def _task1_verification(recipes: list[tuple[str, Run, str, str]], output: Path) -> None:
    """Keep the published verification experiment separate from the local split.
    Args:
        recipes (list[tuple[str, Run, str, str]]): 选定的配方列表。
        output (Path): 输出目录。
    """
    fig, (published, local) = plt.subplots(
        2, 1, figsize=(WIDTH, 5.0), height_ratios=(1, 1.45), layout="constrained",
    )
    counts, plain, affine = zip(*KOCH_VERIFICATION)
    base_k = [count // 1000 for count in counts]
    published.plot(base_k, plain, color=BLUE, marker="o", label="No affine copies")
    published.plot(base_k, affine, color=ORANGE, marker="s", linestyle="--", label="8 affine copies")
    for series, offset in ((plain, -11), (affine, 6)):
        for x, value in zip(base_k, series, strict=True):
            published.annotate(f"{value:.2f}", (x, value), xytext=(0, offset),
                               textcoords="offset points", ha="center")
    published.set(title="(a) Koch et al. (2015), Table 1", xlabel="Base training pairs (thousands)",
                  ylabel="Verification accuracy (%)", xticks=base_k, xlim=(14, 166), ylim=(89.9, 94.6))
    published.legend(loc="upper left", ncols=2)
    published.grid(axis="y", alpha=0.25)

    rows = range(len(recipes))
    labels = [label for label, _, _, _ in recipes]
    verification = [100 * run.metrics["verification_accuracy"] for _, run, _, _ in recipes]
    one_shot = [_one_shot_test(run) for _, run, _, _ in recipes]
    local.scatter(verification, [row - 0.15 for row in rows], color=BLUE, marker="o",
                  label="Verification, 10,000 pairs", zorder=3)
    local.scatter(one_shot, [row + 0.15 for row in rows], color=ORANGE, marker="D",
                  label="20-way 1-shot, 400 queries", zorder=3)
    local.set(title="(b) Local Task 1 test results", xlabel="Test accuracy (%)",
              yticks=list(rows), yticklabels=labels, xlim=(15, 97))
    local.invert_yaxis()
    handles, legend_labels = local.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=2)
    local.grid(axis="x", alpha=0.25)
    save_figure(fig, output, "fig03_task1_verification")


def _epoch_history(run: Run, field: str) -> list[float]:
    """从 CSV 读取一条逐轮指标曲线，保持训练时的顺序。
    Args:
        run (Run): 运行记录。
        field (str): 要读取的字段名。
    Returns:
        list[float]: 指标值列表。
    """
    values = [float(row[field]) for row in run.history]
    return values


def _draw_validation_curve(ax, run: Run, label: str, color: str, line: str) -> None:
    """按累计批次数绘制验证准确率，并标出选择的检查点。
    Args:
        ax: Matplotlib 轴对象。
        run (Run): 运行记录。
        label (str): 标签。
        color (str): 颜色。
        line (str): 线型。
    """
    updates = [int(row["epoch"]) * _batches_per_epoch(run) for row in run.history]
    accuracy = [100 * value for value in _epoch_history(run, "validation_one_shot_accuracy")]
    ax.plot(updates, accuracy, color=color, linestyle=line, label=label)
    best_epoch = run.metrics["best_epoch"]
    ax.scatter(updates[best_epoch - 1], accuracy[best_epoch - 1], color=color, s=18, zorder=4)


def _draw_bce(ax, run: Run, title: str) -> None:
    """比较同一运行的训练和验证成对二元交叉熵。
    Args:
        ax: Matplotlib 轴对象。
        run (Run): 运行记录。
        title (str): 子图标题。
    """
    epochs = _epoch_history(run, "epoch")
    ax.plot(epochs, _epoch_history(run, "train_loss"), color=BLUE, label="Train")
    ax.plot(epochs, _epoch_history(run, "validation_loss"), color=ORANGE,
            linestyle="--", label="Validation")
    ax.axvline(run.metrics["best_epoch"], color=GREY, linestyle=":", label="Best 20-way epoch")
    ax.set(title=title, xlabel="Epoch", ylabel="Pair binary cross-entropy")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best")


def _task1_learning(recipes: list[tuple[str, Run, str, str]], output: Path) -> None:
    """并列比较两种输入布局的验证曲线及代表运行的损失。
    Args:
        recipes (list[tuple[str, Run, str, str]]): 选定的配方列表。
        output (Path): 输出目录。
    """
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.35), layout="constrained")
    paper, course = axes[0]
    for label, run, color, line in recipes:
        if run.config["architecture"] == "spatial28":
            ax = course
        else:
            ax = paper
        label = label.removeprefix("28 px, ").removeprefix("105 px, ")
        _draw_validation_curve(ax, run, label, color, line)
    for ax, title in zip((paper, course), ("(a) 105 px", "(b) 28 px"), strict=True):
        ax.set(title=title, xlabel="Training batches", ylabel="20-way validation accuracy (%)",
               xscale="log", ylim=(0, 78))
        ax.grid(axis="y", alpha=0.25)
    paper.set(xticks=(1000, 10000), xticklabels=("1k", "10k"))
    course.set(xticks=(1000, 10000, 100000), xticklabels=("1k", "10k", "100k"))
    paper.legend(loc="upper left")
    course.legend(loc="lower right")
    paper_run = next(run for label, run, _, _ in recipes if label == "105 px, 90k (AMP)")
    course_run = next(run for label, run, _, _ in recipes if label == "28 px, 90k")
    _draw_bce(axes[1, 0], paper_run, "(c) 105 px, 90k (AMP)")
    _draw_bce(axes[1, 1], course_run, "(d) 28 px, 90k")
    save_figure(fig, output, "fig04_task1_learning_diagnostics")


def _task2_grid(runs: list[Run]) -> dict[tuple[tuple[int, int], int, float], Run]:
    """按配对池、种子和损失间隔为课程网格建立索引。
    Args:
        runs (list[Run]): 运行记录列表。
    Returns:
        dict[tuple[tuple[int, int], int, float], Run]: 网格索引。
    """
    result = {}
    for run in runs:
        config = run.config
        if (config["architecture"] == "spatial28"
                and not config.get("train_cross_drawer_negatives")
                and config["seed"] in SEEDS and config["margin"] in MARGINS and _pool(run) in POOLS):
            key = (_pool(run), config["seed"], config["margin"])
            if key in result:
                raise ValueError(f"Task 2 grid cell has multiple archives: {key}")
            result[key] = run
    return result


def _apply_holm_correction(comparisons: list[dict], field: str) -> None:
    """对同一检验的所有间隔对照执行 Holm 逐步校正。
    Args:
        comparisons (list[dict]): 逐题对照结果列表。
        field (str): 要校正的字段名。
    """
    ordered = sorted(comparisons, key=lambda result: result[field])
    previous = 0.0
    count = len(ordered)
    for index, result in enumerate(ordered):
        scaled = (count - index) * result[field]
        adjusted = min(1.0, max(previous, scaled))
        result[f"{field}_holm"] = adjusted
        previous = adjusted


def _repeat_margin_statistics(
    grid: dict[tuple[tuple[int, int], int, float], Run],
) -> tuple[dict[str, int], list[dict]]:
    """从批次归档重算选距和固定欧氏距离的 27 项逐题对照。
    Args:
        grid (dict[tuple[tuple[int, int], int, float], Run]): 网格索引。
    Returns:
        tuple[dict[str, int], list[dict]]: 固定欧氏距离的正确计数和逐题对照结果。
    """
    fixed_counts = {}
    comparisons = []
    for pool, scheme in zip(POOLS, POOL_SCHEMES, strict=True):
        for seed in SEEDS:
            for margin in MARGINS:
                run = grid[pool, seed, margin]
                fixed_path = run.path / "fixed-euclidean" / "metrics.json"
                fixed = read_json(fixed_path)
                if fixed.get("distance_metric") != "euclidean":
                    raise ValueError(f"缺少固定欧氏距离的测试结果：{fixed_path}")
                fixed_counts[run.key] = fixed["correct"]
            for margin_before, margin_after in combinations(MARGINS, 2):
                baseline = grid[pool, seed, margin_before]
                candidate = grid[pool, seed, margin_after]
                result = compare_runs(baseline.path, candidate.path)
                result["scheme"] = scheme
                result["seed"] = seed
                result["margin_before"] = margin_before
                result["margin_after"] = margin_after
                result["baseline"] = baseline.key
                result["candidate"] = candidate.key
                fixed = compare_runs(baseline.path / "fixed-euclidean", candidate.path / "fixed-euclidean")
                result["fixed_euclidean"] = {
                    "wrong_to_right": fixed["wrong_to_right"],
                    "right_to_wrong": fixed["right_to_wrong"],
                    "delta_correct": fixed["candidate_correct"] - fixed["baseline_correct"],
                    "mcnemar_exact_p": fixed["mcnemar_exact_p"],
                    "alphabet_permutation_p": fixed["alphabet_permutation_p"],
                }
                comparisons.append(result)
    _apply_holm_correction(comparisons, "mcnemar_exact_p")
    _apply_holm_correction(comparisons, "alphabet_permutation_p")
    return fixed_counts, comparisons


def _task2_grid_figure(grid: dict, output: Path) -> None:
    """按配对方案分列，展示三种子间隔网格及等权均值。
    Args:
        grid (dict): 网格索引。
        output (Path): 输出目录。
    """
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.45), sharex=True, sharey="row", layout="constrained")
    for index, (pool, label) in enumerate(zip(POOLS, POOL_LABELS, strict=True)):
        axes[0, index].set_title(f"({chr(97 + index)}) {label}")
        axes[1, index].set_title(f"({chr(100 + index)}) {label}")
        for row, measure in enumerate((_one_shot_validation, _one_shot_test)):
            ax = axes[row, index]
            series = [
                [measure(grid[pool, seed, margin]) for margin in MARGINS]
                for seed in SEEDS
            ]
            for points, (color, marker, line) in zip(series, SEED_STYLES, strict=True):
                ax.plot(MARGINS, points, color=color, marker=marker, linestyle=line,
                        markersize=3.5, linewidth=0.9)
            means = [mean(values) for values in zip(*series, strict=True)]
            ax.plot(MARGINS, means, color="black", linewidth=1.5, alpha=0.72)
            if row == 0:
                ylim = (58, 72)
            else:
                ylim = (64, 78)
            ax.set(xticks=MARGINS, ylim=ylim)
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
            ax.grid(axis="y", alpha=0.25)
            if row == 1:
                ax.set_xlabel("Margin")
    axes[0, 0].set_ylabel("Best 20-way validation (%)")
    axes[1, 0].set_ylabel("20-way test accuracy (%)")
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle=line, markersize=4, label=f"Seed {seed}")
        for seed, (color, marker, line) in zip(SEEDS, SEED_STYLES, strict=True)
    ]
    handles.append(Line2D([], [], color="black", linewidth=1.5, label="Mean across seeds"))
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    save_figure(fig, output, "fig05_task2_margin_and_pool")


def _delta_points(ax, before: list[Run], after: list[Run], title: str) -> dict:
    """在各自种子内计算准确率差值，保留验证与正式测试的口径。
    Args:
        ax: Matplotlib 轴对象。
        before (list[Run]): 参考运行列表。
        after (list[Run]): 对照运行列表。
        title (str): 子图标题。
    Returns:
        dict: 各种子间的验证与正式测试差值，以及均值和标准差。
    """
    measures = (_one_shot_validation, _one_shot_test)
    series = [[measure(new) - measure(old) for old, new in zip(before, after, strict=True)]
              for measure in measures]
    for values, offset, color, marker, label in zip(
        series, (-0.12, 0.12), (BLUE, ORANGE), ("o", "s"), ("Validation", "Test"), strict=True,
    ):
        ax.scatter([index + offset for index in range(len(SEEDS))], values, s=27, color=color,
                   marker=marker, label=label, zorder=3)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set(title=title, xlabel="Seed", ylabel="Change (percentage points)",
           xlim=(-0.45, 2.45), xticks=range(len(SEEDS)), xticklabels=SEEDS)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    result = {
        "validation_pp_by_seed": dict(zip(SEEDS, series[0], strict=True)),
        "test_pp_by_seed": dict(zip(SEEDS, series[1], strict=True)),
        "mean_validation_pp": mean(series[0]),
        "mean_test_pp": mean(series[1]),
        "test_pp_sample_sd": stdev(series[1]),
    }
    return result


def _task2_ablations(grid: dict, cross_drawer: list[Run], paper: Run, output: Path) -> dict:
    """分面比较基础配对数量、跨编号负例、输入尺寸和实测耗时。
    Args:
        grid (dict): 网格索引。
        cross_drawer (list[Run]): 跨编号负例运行列表。
        paper (Run): 论文复现运行。
        output (Path): 输出目录。
    Returns:
        dict: 各种子间的验证与正式测试差值，以及均值和标准差。
    """
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.05), layout="constrained")
    baseline = [grid[(30000, 0), seed, 1.5] for seed in SEEDS]
    larger = [grid[(90000, 0), seed, 1.5] for seed in SEEDS]
    pool_change = _delta_points(axes[0, 0], baseline, larger, "(a) 90k vs 30k, margin 1.5")
    drawer_change = _delta_points(axes[0, 1], baseline, cross_drawer, "(b) Cross-drawer vs original negatives")
    for ax in axes[0]:
        ax.set(ylim=(-3.5, 5.65), yticks=(-2, 0, 2, 4))

    configurations = [grid[(30000, 0), 42, 0.5], paper, baseline[0]]
    labels = ["28 px\nmargin 0.5", "105 px\nmargin 0.5", "28 px\nmargin 1.5"]
    positions = range(len(configurations))
    accuracy = axes[1, 0]
    for offset, measure, color, marker, label in zip(
        (-0.12, 0.12), (_one_shot_validation, _one_shot_test),
        (BLUE, ORANGE), ("o", "s"), ("Validation", "Test"), strict=True,
    ):
        accuracy.scatter([index + offset for index in positions],
                         [measure(run) for run in configurations],
                         color=color, marker=marker, s=27, label=label, zorder=3)
    accuracy.set(title="(c) Input profiles, 30k pairs", ylabel="20-way accuracy (%)",
                 xlim=(-0.45, 2.45), ylim=(60, 77.5), xticks=list(positions), xticklabels=labels)
    accuracy.legend(loc="upper left")
    accuracy.grid(axis="y", alpha=0.25)

    timing = axes[1, 1]
    seconds = [_seconds_per_epoch(run) for run in configurations]
    timing.scatter(list(positions), seconds, color=TEAL, marker="D", s=27, zorder=3)
    for index, value in enumerate(seconds):
        timing.annotate(f"{value:.1f} s", (index, value), xytext=(0, 7), ha="center",
                        textcoords="offset points")
    timing.set(title="(d) Runtime, train and validation", ylabel="Median seconds per epoch",
               xlim=(-0.45, 2.45), ylim=(5, 1500), yscale="log", xticks=list(positions), xticklabels=labels)
    timing.set(yticks=(10, 100, 1000), yticklabels=("10", "100", "1,000"))
    timing.grid(axis="y", alpha=0.25)
    save_figure(fig, output, "fig06_task2_sampling_and_input")
    result = {
        "90k_vs_30k_margin_1_5": pool_change,
        "cross_drawer_vs_original_margin_1_5": drawer_change,
        "input_profiles_seed_42": [_run_summary(run) for run in configurations],
        "paper_vs_course_same_margin_median_runtime_ratio": seconds[1] / seconds[0],
    }
    return result


def _task2_learning(grid: dict, output: Path) -> list[dict]:
    """固定间隔后比较三个训练池的损失与 20-way 验证曲线。
    Args:
        grid (dict): 网格索引。
        output (Path): 输出目录。
    Returns:
        list[dict]: 每个运行的最佳轮次、损失和验证准确率。
    """
    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(WIDTH, 2.95), layout="constrained")
    diagnostics = []
    for pool, label, (color, line, marker) in zip(POOLS, POOL_LABELS, POOL_STYLES, strict=True):
        run = grid[pool, 42, 1.5]
        updates = [int(row["epoch"]) * _batches_per_epoch(run) for row in run.history]
        train_loss = _epoch_history(run, "train_loss")
        validation_loss = _epoch_history(run, "validation_loss")
        one_shot = [
            100 * max(float(row["validation_euclidean_accuracy"]), float(row["validation_manhattan_accuracy"]))
            for row in run.history
        ]
        best = run.metrics["best_epoch"] - 1
        loss_ax.plot(updates, train_loss, color=color, linestyle="-", marker=marker,
                     markersize=2.5, markevery=(0, 4))
        loss_ax.plot(updates, validation_loss, color=color, linestyle="--", marker=marker,
                     markersize=2.5, markevery=(2, 4))
        accuracy_ax.plot(updates, one_shot, color=color, linestyle=line, marker=marker,
                         markersize=2.5, markevery=(0, 4), label=label)
        accuracy_ax.scatter(updates[best], one_shot[best], color=color, s=19, zorder=4)
        diagnostics.append({
            "run": run.key,
            "best_epoch": best + 1,
            "best_updates": updates[best],
            "best_checkpoint_train_loss": train_loss[best],
            "last_train_loss": train_loss[-1],
            "best_checkpoint_validation_loss": validation_loss[best],
            "last_validation_loss": validation_loss[-1],
            "best_validation_accuracy_pct": one_shot[best],
            "last_validation_accuracy_pct": one_shot[-1],
        })
    loss_ax.set(title="(a) Contrastive losses", ylabel="Mean contrastive loss")
    accuracy_ax.set(title="(b) 20-way validation", ylabel="Best of L1 and L2 (%)")
    for ax in (loss_ax, accuracy_ax):
        ax.set_xlabel("Training batches (thousands)")
        ax.xaxis.set_major_formatter(lambda x, _: f"{x/1000:g}")
        ax.grid(axis="y", alpha=0.25)
    loss_ax.legend(handles=[
        Line2D([], [], color=GREY, linestyle="-", label="Train"),
        Line2D([], [], color=GREY, linestyle="--", label="Validation"),
    ], loc="best")
    handles, legend_labels = accuracy_ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=3)
    save_figure(fig, output, "fig07_task2_learning_diagnostics")
    return diagnostics


def _task1_comparisons(recipes: list[tuple[str, Run, str, str]]) -> list[dict]:
    """按论文中对照的配方计算逐题对照。
    Args:
        recipes (list[tuple[str, Run, str, str]]): 选定的配方列表。
    Returns:
        list[dict]: 每组对照的验证与正式测试差值，以及均值和标准差。
    """
    runs_by_label = {label: run for label, run, _, _ in recipes}
    comparisons = (
        ("Score layer L2", "105 px, 30k (AMP)", "105 px, 30k (higher L2)"),
        ("Affine copies at 30k base pairs", "105 px, 30k (AMP)", "105 px, 30k + 2 affine"),
        ("90k effective pairs per epoch", "105 px, 30k + 2 affine", "105 px, 90k (AMP)"),
        ("Precision and momentum update", "105 px, 90k (FP32, old SGD)", "105 px, 90k (AMP)"),
        ("90k profiles with different devices and precision", "105 px, 90k (AMP)", "28 px, 90k"),
        ("28 px profiles, augmentation and effective pair budget", "28 px, 90k", "28 px, 90k + 8 affine"),
    )
    results = []
    for label, baseline_label, candidate_label in comparisons:
        baseline = runs_by_label[baseline_label]
        candidate = runs_by_label[candidate_label]
        paired = compare_runs(baseline.path, candidate.path)
        results.append({"comparison": label, "baseline": baseline.key, "candidate": candidate.key, **paired})
    return results


def render(runs: dict[str, Run], output_dir: Path) -> dict:
    """渲染任务 1 和任务 2 的图表和统计数据。
    Args:
        runs (dict[str, Run]): 运行记录字典。
        output_dir (Path): 输出目录。
    Returns:
        dict: 任务 1 和任务 2 的统计数据。
    """
    pair_runs = [run for run in runs.values() if "train_pairs" in run.config.get("training", {})]
    task1 = [run for run in pair_runs if "margin" not in run.config]
    task2 = [run for run in pair_runs if "margin" in run.config and run.metrics]
    recipes = _task1_recipes(task1)
    _task1_verification(recipes, output_dir)
    _task1_learning(recipes, output_dir)

    grid = _task2_grid(task2)
    _task2_grid_figure(grid, output_dir)
    cross_drawer = sorted(
        (run for run in task2 if run.config.get("train_cross_drawer_negatives")),
        key=lambda run: run.config["seed"],
    )
    paper = next(
        run for run in task2 if run.config["architecture"] == "paper105" and not run.config.get("amp")
        and run.config["seed"] == 42 and run.config["margin"] == 0.5 and _pool(run) == (30000, 0)
    )
    ablations = _task2_ablations(grid, cross_drawer, paper, output_dir)
    dynamics = _task2_learning(grid, output_dir)
    runs_dir = paper.path.parents[len(Path(paper.key).parts) - 1]
    grid_statistics = read_json(runs_dir / "task2-margin-grid-repeat" / "margin_grid_statistics.json")
    fixed_euclidean_counts = {
        row["run"].removeprefix("runs/"): row["fixed_euclidean_correct"]
        for row in grid_statistics.get("archives", [])
    }
    grid_pairwise_tests = grid_statistics.get("test_comparisons", [])
    if not grid_statistics and any((run.path / "fixed-euclidean").is_dir() for run in grid.values()):
        fixed_euclidean_counts, grid_pairwise_tests = _repeat_margin_statistics(grid)
    grid_summary = []
    for pool, label in zip(POOLS, POOL_LABELS, strict=True):
        for margin in MARGINS:
            cohort = [grid[pool, seed, margin] for seed in SEEDS]
            validations = [_one_shot_validation(run) for run in cohort]
            tests = [_one_shot_test(run) for run in cohort]
            details = [
                {**_run_summary(run), "fixed_euclidean_test_correct": fixed_euclidean_counts.get(run.key)}
                for run in cohort
            ]
            grid_summary.append({
                "pool": label,
                "margin": margin,
                "validation_mean_pct": mean(validations),
                "validation_sample_sd_pp": stdev(validations),
                "test_mean_pct": mean(tests),
                "test_sample_sd_pp": stdev(tests),
                "runs": details,
            })

    result = {
        "task1": {
            "koch_table_1": [
                {
                    "base_pairs": n,
                    "plain_test_verification_pct": plain,
                    "eight_affine_test_verification_pct": affine,
                }
                for n, plain, affine in KOCH_VERIFICATION
            ],
            "koch_table_2_conv_one_shot_pct": 92.0,
            "koch_table_2_trials": 400,
            "source": "Koch et al. (2015), §4.2–4.3, Tables 1 and 2, docs/oneshot1.pdf",
            "comparability": (
                "Table 1 reports one value per recipe at its best checkpoint and threshold. "
                "The article provides 10,000 verification validation pairs, with no reported "
                "verification test pair count, replicate spread, or specific per-layer winners. "
                "Table 2 reports the best convolutional result on 400 20-way queries. "
                "The exact recipe for that result is unspecified. Local files report test "
                "verification on 10,000 pairs and 20-way accuracy on 400 Lake queries. "
                "The preferred paper-size 30k and 90k no-affine baselines match the published "
                "image size, base pair budget and augmentation setting. These outcomes use "
                "different recorded optimization choices and independently sampled pairs."
            ),
            "local_complete_runs": [
                {"label": label, **_run_summary(run)} for label, run, _, _ in recipes
            ],
            "local_partial_runs": [_run_summary(run) for run in task1 if not run.metrics],
            "paired_one_shot_comparisons": _task1_comparisons(recipes),
            "reported_without_run_archive": [
                {
                    "architecture": "valid28",
                    "base_pairs": 30000,
                    "test_one_shot_pct": 41.50,
                    "test_verification_pct": 79.39,
                },
                {
                    "architecture": "spatial28",
                    "base_pairs": 30000,
                    "test_one_shot_pct": 54.25,
                    "test_verification_pct": 83.24,
                },
            ],
        },
        "task2": {
            "grid": grid_summary,
            "grid_pairwise_tests": grid_pairwise_tests,
            "cross_drawer_runs": [_run_summary(run) for run in cross_drawer],
            "fixed_euclidean_evaluation_only": [
                {
                    "run": run.key,
                    "source": read_json(run.path / "source.json"),
                    "test_correct": run.metrics["correct"],
                    "test_trial_count": run.metrics["trial_count"],
                }
                for run in runs.values()
                if run.key.startswith("course-seed-repeat/fixed-euclidean/") and run.metrics
            ],
            "comparisons": ablations,
            "learning_diagnostics": dynamics,
        },
    }
    return result
