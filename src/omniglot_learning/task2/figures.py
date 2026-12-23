"""输出对比损失网络结构、训练曲线和间隔对照图。"""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from ..common.figures import (
    BLUE, FIGURE_STYLE, RUST, diagram_arrow, diagram_node, encoder_canvas,
    finish_axis, plot_learning_curves, read_history, read_json, save_figure,
)
from ..task_t.figures import plot_encoder_figure
from ..task_t.model import VIT_ARCHITECTURES

DISTANCES = (("euclidean", "Euclidean (L2)"), ("manhattan", "Manhattan (L1)"))


def plot_architecture(output_dir: Path, architecture: str, embedding_dim: int) -> None:
    """展示共享编码、基于欧氏距离的训练，以及最近邻推断。

    Args:
        output_dir (Path): 已创建的结构图输出目录。
        architecture (str): 当前课程版或原尺寸版 CNN 布局。
        embedding_dim (int): 两支共享编码器的嵌入维数。
    """
    if architecture in VIT_ARCHITECTURES:
        plot_encoder_figure(
            output_dir, architecture, embedding_dim, "contrastive_architecture",
            "(a) Shared Vision Transformer encoder for image pairs",
        )
        return
    with rc_context(FIGURE_STYLE):
        projection = f"Flatten / FC\nL2 normalization\n{embedding_dim:,} features"
        figure, axis = encoder_canvas(architecture, projection, "(a) Shared CNN for one image")
        axis.text(0.5, 41, "(b) Contrastive training", fontsize=11, fontweight="bold")
        for y, index in ((29, 1), (18, 2)):
            diagram_node(axis, 0.5, y, 13, 8, f"Image $x_{index}$")
            diagram_arrow(axis, (13.5, y + 4), (17, y + 4))
            diagram_node(axis, 17, y, 15, 8, "Shared CNN")
            diagram_arrow(axis, (32, y + 4), (36, y + 4))
            diagram_node(axis, 36, y, 11, 8, f"$h_{index}$")
            diagram_arrow(axis, (47, y + 4), (51, 27.5))
        axis.plot([24.5, 24.5], [26, 29], linestyle="--", color=BLUE, linewidth=0.9)
        axis.text(22.5, 27.5, "tied weights", ha="right", va="center", color=BLUE, fontsize=8)
        diagram_node(axis, 51, 23.5, 17, 8, "Euclidean\ndistance", fill="#f7f5ee")
        diagram_arrow(axis, (68, 27.5), (72, 27.5))
        diagram_node(axis, 72, 22.5, 27, 10, "Contrastive loss\nPair label and margin", fill="#f7f5ee")

        axis.text(0.5, 12, "(c) 20-way 1-shot inference", fontsize=11, fontweight="bold")
        diagram_node(axis, 0.5, 1, 37, 8, "Encode query and 20 candidates")
        diagram_arrow(axis, (37.5, 5), (41, 5))
        diagram_node(axis, 41, 1, 29, 8, "Validation-selected distance")
        diagram_arrow(axis, (70, 5), (74, 5))
        diagram_node(axis, 74, 1, 25, 8, "Select nearest candidate")
        save_figure(figure, output_dir, "contrastive_architecture")


def read_margin_results(run_dirs: list[Path]) -> list[dict]:
    """校验间隔对照采用同一数据、训练预算和验证协议。

    Args:
        run_dirs (list[Path]): 用于对照的归档目录，每个间隔提供一个目录。

    Returns:
        list[dict]: 按间隔升序排列的最佳验证记录。

    Raises:
        ValueError: 归档的对照条件不一致、间隔重复或间隔记录与配置不符。
    """
    reference = None
    by_margin = {}
    for run_dir in run_dirs:
        config = read_json(run_dir / "config.json")
        split = read_json(run_dir / "split.json")
        result = read_json(run_dir / "validation.json")
        fields = ("architecture", "embedding_dim", "seed", "training", "amp")
        settings = [config[key] for key in fields]
        # 历史默认归档可能省略采样和加载选项，按原来的关闭状态比较。
        for field in ("matched_train_pairs", "batched_pairs"):
            settings.append(config.get(field, False))
        settings.append(config.get("validation_interval_batches", 0))
        settings.append(split["sha256"])
        settings.append(result["trial_count"])
        if reference is None:
            reference = settings
        if settings != reference:
            raise ValueError(f"间隔对照的数据、训练或验证设置不同：{run_dir}")
        margin = float(result["margin"])
        if margin != float(config["margin"]):
            raise ValueError(f"运行配置与验证记录的间隔不同：{run_dir}")
        if margin in by_margin:
            raise ValueError(f"间隔 {margin:g} 提供了多次运行，请明确选择其中一次")
        by_margin[margin] = result
    results = [by_margin[margin] for margin in sorted(by_margin)]
    return results


def plot_margin_results(output_dir: Path, results: list[dict]) -> None:
    """绘制每个间隔在其最佳检查点上的两种验证准确率。

    Args:
        output_dir (Path): 间隔对照图的输出目录。
        results (list[dict]): 各间隔在各自最佳轮次上的验证记录，含欧氏和曼哈顿两种结果。
    """
    margins = [float(row["margin"]) for row in results]
    figure = Figure(figsize=(7.2, 3.65), layout="constrained")
    axis = figure.subplots()
    for (key, label), color, line_style, marker in zip(DISTANCES, (BLUE, RUST), ("-", "--"), ("o", "s")):
        values = [100 * row["metrics_by_distance"][key]["one_shot_accuracy"] for row in results]
        axis.plot(margins, values, color=color, linestyle=line_style, label=label, marker=marker)
    # 每个间隔各用该运行选出的最佳轮次，两条线都取自同一个检查点。
    for row in results:
        if row["distance_metric"] == "euclidean":
            color = BLUE
        else:
            color = RUST
        axis.scatter(
            row["margin"], 100 * row["one_shot_accuracy"],
            facecolors="none", edgecolors=color, s=105, linewidths=1, zorder=4,
        )
    axis.set_xticks(margins)
    axis.set_xlabel("Contrastive margin $m$")
    axis.set_ylabel("Validation accuracy (%)")
    axis.set_title(f"Margin comparison on {results[0]['trial_count']} validation queries", loc="left")
    axis.legend(title="Ring marks the selected metric at each margin", frameon=False)
    finish_axis(axis)
    save_figure(figure, output_dir, "margin_selection")


def render_figures(run_dir: Path, margin_runs: list[Path]) -> None:
    """按保存的运行记录生成图件，可显式加入其他间隔的运行目录。

    Args:
        run_dir (Path): 提供结构和学习曲线数据的主运行目录。
        margin_runs (list[Path]): 可选的额外间隔归档。提供后才生成间隔对照图。
    """
    config = read_json(run_dir / "config.json")
    validation = read_json(run_dir / "validation.json")
    history = read_history(run_dir)
    if margin_runs:
        margin_results = read_margin_results([run_dir, *margin_runs])
    else:
        margin_results = []
    output_dir = run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_architecture(output_dir, config["architecture"], config["embedding_dim"])
    distance_metric = validation["distance_metric"]
    if distance_metric == "euclidean":
        color = BLUE
    else:
        color = RUST
    distance_labels = dict(DISTANCES)
    best_label = f" · {distance_labels[distance_metric]}"
    if "best_batch" in validation:
        best_label += f" · batch {validation['best_batch']:,}"
    with rc_context(FIGURE_STYLE):
        plot_learning_curves(
            output_dir, history, validation, "Contrastive loss",
            [("train_loss", "Training"), ("validation_loss", "Validation pairs")],
            [("validation_euclidean_accuracy", "Euclidean (L2)"), ("validation_manhattan_accuracy", "Manhattan (L1)")],
            best_color=color, best_label=best_label,
        )
        if margin_results:
            plot_margin_results(output_dir, margin_results)
        if config.get("validation_interval_batches"):
            plot_batch_validation(output_dir, read_history(run_dir, "batch_validation.csv"), validation)


def plot_batch_validation(output_dir: Path, rows: list[dict[str, str]], validation: dict) -> None:
    """用累计批次标出轮内和轮末验证，以及正式评估采用的检查点。
    Args:
        output_dir (Path): 图件输出目录。
        rows (list[dict[str, str]]): 逐批次验证日志。
        validation (dict): 按验证表现选出的检查点摘要。
    """
    batches = [int(row["cumulative_train_batches"]) for row in rows]
    figure = Figure(figsize=(7.2, 3.65), layout="constrained")
    axis = figure.subplots()
    for (metric, label), color in zip(DISTANCES, (BLUE, RUST), strict=True):
        accuracies = [100 * float(row[f"validation_{metric}_accuracy"]) for row in rows]
        axis.plot(batches, accuracies, label=label, color=color)
    best_batch = validation["best_batch"]
    axis.axvline(best_batch, linestyle=":", color="0.4", label=f"Selected batch {best_batch:,}")
    axis.set_xlabel("Cumulative training batches")
    axis.set_ylabel("Validation accuracy (%)")
    axis.set_title("20-way validation within and at the end of each epoch", loc="left")
    axis.legend(frameon=False)
    finish_axis(axis)
    save_figure(figure, output_dir, "batch_validation")
