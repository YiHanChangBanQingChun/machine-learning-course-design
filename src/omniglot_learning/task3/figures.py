"""输出三胞胎网络结构、训练曲线和三元组诊断图。"""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from ..common.figures import (
    BLUE, FIGURE_STYLE, diagram_arrow, diagram_node, encoder_canvas, finish_axis,
    plot_epoch_series, plot_learning_curves, read_history, read_json, save_figure,
)
from ..task_t.figures import plot_encoder_figure
from ..task_t.model import VIT_ARCHITECTURES


def plot_batch_validation(output_dir: Path, rows: list[dict[str, str]], validation: dict) -> None:
    """用累计批次标出轮内和轮末验证，以及正式评估采用的检查点。

    Args:
        output_dir (Path): 已创建的图件输出目录。
        rows (list[dict[str, str]]): batch_validation.csv 的逐行记录。
        validation (dict): 训练结束后的最佳验证摘要。
    """
    batches = [int(row["cumulative_train_batches"]) for row in rows]
    accuracies = [100 * float(row["validation_one_shot_accuracy"]) for row in rows]
    with rc_context(FIGURE_STYLE):
        figure = Figure(figsize=(7.2, 3.4), layout="constrained")
        axis = figure.subplots()
        axis.plot(batches, accuracies, color=BLUE, label="20-way one-shot")
        best_batch = validation.get("best_batch")
        if best_batch is not None:
            axis.axvline(best_batch, linestyle=":", color="0.4", label=f"Selected batch {best_batch:,}")
        axis.set_xlabel("Cumulative training batches")
        axis.set_ylabel("Validation accuracy (%)")
        axis.set_title("20-way validation within and at the end of each epoch", loc="left")
        axis.legend(frameon=False)
        finish_axis(axis)
        save_figure(figure, output_dir, "batch_validation")


def plot_architecture(output_dir: Path, architecture: str, embedding_dim: int) -> None:
    """显示锚点同时参与两个平方距离，三个分支共用 CNN 权重。

    Args:
        output_dir (Path): 已创建的结构图输出目录。
        architecture (str): 共享 CNN 的输入尺寸和层布局。
        embedding_dim (int): 每支编码器的嵌入宽度。
    """
    if architecture in VIT_ARCHITECTURES:
        plot_encoder_figure(
            output_dir, architecture, embedding_dim, "triplet_architecture",
            "(a) Shared Vision Transformer encoder for triplets",
        )
        return
    with rc_context(FIGURE_STYLE):
        projection = f"Flatten / FC\nL2 normalization\n{embedding_dim:,} features"
        figure, axis = encoder_canvas(architecture, projection, "(a) Shared CNN for one image")
        axis.text(0.5, 41, "(b) Triplet training", fontsize=11, fontweight="bold")
        branches = ((30, "Positive $x_p$", "$h_p$"), (19, "Anchor $x_a$", "$h_a$"), (8, "Negative $x_n$", "$h_n$"))
        for y, label, embedding in branches:
            diagram_node(axis, 0.5, y, 15, 8, label)
            diagram_arrow(axis, (15.5, y + 4), (19, y + 4))
            diagram_node(axis, 19, y, 15, 8, "Shared CNN")
            diagram_arrow(axis, (34, y + 4), (38, y + 4))
            diagram_node(axis, 38, y, 10, 8, embedding)
        for lower, upper in ((16, 19), (27, 30)):
            axis.plot([26.5, 26.5], [lower, upper], linestyle="--", color=BLUE, linewidth=0.9)
        axis.text(24.5, 28.5, "tied weights", ha="right", va="center", color=BLUE, fontsize=8)
        diagram_node(axis, 54, 26, 20, 8, r"$d_{ap}=\Vert h_a-h_p\Vert_2^2$", fill="#f7f5ee")
        diagram_node(axis, 54, 12, 20, 8, r"$d_{an}=\Vert h_a-h_n\Vert_2^2$", fill="#f7f5ee")
        for start, end in ((34, 31.5), (23, 28.5), (23, 17.5), (12, 14.5)):
            diagram_arrow(axis, (48, start), (54, end))
        diagram_arrow(axis, (74, 30), (79, 25.2))
        diagram_arrow(axis, (74, 16), (79, 20.8))
        loss = "Triplet loss\n" + r"$\max(0,d_{ap}-d_{an}+m)$"
        diagram_node(axis, 79, 17, 20, 12, loss, fill="#f7f5ee")
        axis.text(
            0.5, 2,
            "Test: encode the query and 20 candidates, then select the Euclidean nearest neighbor.",
            fontsize=9,
        )
        save_figure(figure, output_dir, "triplet_architecture")


def plot_triplet_diagnostics(output_dir: Path, history: list[dict[str, str]], margin: float) -> None:
    """绘制验证正负距离均值和实际违反间隔的样本比例。

    Args:
        output_dir (Path): 诊断图的输出目录。
        history (list[dict[str, str]]): 由 history.csv 读出的逐轮验证指标。
        margin (float): 当前模型用于判定活跃三元组的平方距离间隔。
    """
    figure = Figure(figsize=(7.2, 4.9), layout="constrained")
    distance_axis, active_axis = figure.subplots(2, 1, sharex=True)
    distances = [
        ("validation_mean_positive_squared_distance", "Anchor–positive"),
        ("validation_mean_negative_squared_distance", "Anchor–negative"),
    ]
    plot_epoch_series(distance_axis, history, distances)
    distance_axis.set_title("(a) Validation triplet distances", loc="left")
    distance_axis.set_ylabel("Mean squared distance")
    distance_axis.legend(frameon=False)
    plot_epoch_series(active_axis, history, [("validation_active_triplet_fraction", "Violating triplets")], scale=100)
    active_axis.set_title(f"(b) Margin violations ($m={margin:g}$)", loc="left")
    active_axis.set_ylabel("Violating triplets (%)")
    active_axis.set_xlabel("Epoch")
    save_figure(figure, output_dir, "triplet_diagnostics")


def render_figures(run_dir: Path) -> None:
    """读取训练记录，生成结构图、训练曲线和三元组诊断图。

    Args:
        run_dir (Path): 含配置、训练历史和最佳验证记录的运行目录。
    """
    config = read_json(run_dir / "config.json")
    validation = read_json(run_dir / "validation.json")
    history = read_history(run_dir)
    output_dir = run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_architecture(output_dir, config["architecture"], config["embedding_dim"])
    with rc_context(FIGURE_STYLE):
        plot_learning_curves(
            output_dir, history, validation, "Triplet loss",
            [("train_loss", "Training"), ("validation_loss", "Validation triplets")],
            [("validation_one_shot_accuracy", "20-way one-shot")],
        )
        plot_triplet_diagnostics(output_dir, history, config["margin"])
        if config.get("validation_interval_batches"):
            plot_batch_validation(output_dir, read_history(run_dir, "batch_validation.csv"), validation)
