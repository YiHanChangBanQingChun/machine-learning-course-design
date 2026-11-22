"""导出训练曲线、真实测试轮次、卷积核和网络结构图。"""

import csv
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from torch import Tensor, nn

from ..common.figures import (
    BLUE, FIGURE_STYLE, GRID, INK, RUST,
    diagram_arrow as _diagram_arrow,
    diagram_node as _diagram_node,
    draw_glyph as _draw_glyph,
    save_figure as _save_figure,
)


def _plot_history(history_path: Path, output_dir: Path) -> None:
    """绘制逐轮 BCE 和验证准确率，并标出最优单样本验证轮次。

    Args:
        history_path (Path): 训练生成的 history.csv 路径。
        output_dir (Path): 训练曲线的输出目录。
    """
    with history_path.open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))

    epochs = []
    train_losses = []
    validation_losses = []
    verification_accuracies = []
    one_shot_accuracies = []
    best_index = 0
    for index, row in enumerate(history):
        epoch = int(row["epoch"])
        train_loss = float(row["train_loss"])
        validation_loss = float(row["validation_loss"])
        verification_accuracy = 100 * float(row["validation_verification_accuracy"])
        one_shot_accuracy = 100 * float(row["validation_one_shot_accuracy"])
        epochs.append(epoch)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        verification_accuracies.append(verification_accuracy)
        one_shot_accuracies.append(one_shot_accuracy)
        if one_shot_accuracy > one_shot_accuracies[best_index]:
            best_index = index

    figure = Figure(figsize=(7.2, 4.9), layout="constrained")
    loss_axis, accuracy_axis = figure.subplots(2, 1, sharex=True)
    loss_axis.plot(epochs, train_losses, color=BLUE, label="Training", marker=".")
    loss_axis.plot(
        epochs, validation_losses, color=RUST, linestyle="--",
        label="Validation pairs", marker=".",
    )
    loss_axis.set_title("(a) Pair verification loss", loc="left")
    loss_axis.set_ylabel("Binary cross-entropy")
    accuracy_axis.plot(
        epochs, one_shot_accuracies, color=BLUE, label="20-way one-shot", marker=".",
    )
    accuracy_axis.plot(
        epochs, verification_accuracies, color=RUST, linestyle="--",
        label="Verification pairs", marker=".",
    )
    accuracy_axis.scatter(
        epochs[best_index], one_shot_accuracies[best_index], s=35,
        color=BLUE, edgecolors="white", linewidths=0.7, zorder=5,
        label=f"Best one-shot epoch ({epochs[best_index]})",
    )
    accuracy_axis.set_title("(b) Validation accuracy", loc="left")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy (%)")
    accuracy_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(epochs) == 1:
        accuracy_axis.set_xticks(epochs)
    for axis in (loss_axis, accuracy_axis):
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    _save_figure(figure, output_dir, "training_curves")


def _plot_episode(predictions_path: Path, output_dir: Path, corpus_images: Tensor) -> None:
    """绘制一张查询图、20 张候选图及其同类概率。

    优先展示首个错误判定。如果所有判定正确，则使用第一条记录。

    Args:
        predictions_path (Path): 评估导出的 predictions.json 路径。
        output_dir (Path): 查询和候选示例图的输出目录。
        corpus_images (Tensor): 按预测记录所用索引排列的预处理图像。
    """
    with predictions_path.open(encoding="utf-8") as file:
        predictions = json.load(file)
    trials = predictions["trials"]
    trial_index = 0
    for index, candidate_trial in enumerate(trials):
        if candidate_trial["target"] != candidate_trial["prediction"]:
            trial_index = index
            break
    trial = trials[trial_index]

    figure = Figure(figsize=(7.3, 5.0))
    # 左侧跨四行显示查询图，右侧每行排列五张候选图。
    grid = figure.add_gridspec(
        4, 6, left=0.065, right=0.97, bottom=0.15, top=0.83,
        width_ratios=[1.25, 1, 1, 1, 1, 1], wspace=0.28, hspace=0.62,
    )
    query_axis = figure.add_subplot(grid[:, 0])
    query_index = trial["query_index"]
    _draw_glyph(query_axis, corpus_images[query_index])
    query_drawer = trial["query_drawer"]
    support_drawer = trial["support_drawer"]
    query_axis.set_title(f"Query\nDrawer {query_drawer}", fontsize=10, pad=5)
    target = trial["target"]
    prediction = trial["prediction"]
    for support_position, support_index in enumerate(trial["support_indices"]):
        row, column = divmod(support_position, 5)
        axis = figure.add_subplot(grid[row, column + 1])
        _draw_glyph(axis, corpus_images[support_index])
        probability = trial["probabilities"][support_position]
        display_index = support_position + 1
        axis.set_title(f"{display_index:02d} · {probability:.4f}", fontsize=8, pad=3)
        if support_position == target:
            true_outline = Rectangle(
                (0, 0), 1, 1, transform=axis.transAxes, linewidth=1.5,
                edgecolor=BLUE, facecolor="none", clip_on=False, zorder=5,
            )
            axis.add_patch(true_outline)
        if support_position == prediction:
            predicted_outline = Rectangle(
                (0.04, 0.04), 0.92, 0.92, transform=axis.transAxes, linewidth=1.4,
                edgecolor=RUST, facecolor="none", linestyle="--", zorder=6,
            )
            axis.add_patch(predicted_outline)

    alphabet = trial["alphabet"].replace("_", " ")
    display_trial = trial_index + 1
    outcome = "correct"
    if target != prediction:
        outcome = "incorrect"
    figure.suptitle(
        f"{alphabet} | 20-way 1-shot test trial {display_trial}",
        y=0.975, fontsize=13, fontweight="bold",
    )
    figure.text(
        0.5, 0.891, f"Support drawer {support_drawer} · prediction {outcome}",
        ha="center", color=INK,
    )
    handles = [
        Line2D([0], [0], color=BLUE, linewidth=1.7, label="True match"),
        Line2D([0], [0], color=RUST, linewidth=1.7, linestyle="--", label="Selected match"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.05))
    figure.text(
        0.5, 0.032, "Candidate labels show index and predicted same-class probability.",
        ha="center", color=INK, fontsize=9,
    )
    _save_figure(figure, output_dir, "one_shot_episode")


def _plot_conv1_filters(model: nn.Module, output_dir: Path) -> None:
    """以统一的对称色标绘制第一层卷积的前 32 个核。

    Args:
        model (nn.Module): 具有 backbone.conv1 权重的已训练孪生网络。
        output_dir (Path): 卷积核图的输出目录。
    """
    weights = model.backbone.conv1.weight.detach().cpu()
    kernels = weights[:32, 0]
    scale = float(kernels.abs().max())
    if scale == 0.0:
        scale = 1.0
    figure = Figure(figsize=(7.2, 3.8), layout="constrained")
    axes = figure.subplots(4, 8)
    for index, axis in enumerate(axes.flat):
        kernel = kernels[index].numpy()
        kernel_image = axis.imshow(
            kernel, cmap="RdBu_r", vmin=-scale, vmax=scale, interpolation="nearest",
        )
        axis.set_axis_off()
    colorbar = figure.colorbar(kernel_image, ax=axes, shrink=0.81, pad=0.024)
    colorbar.set_label("Weight")
    kernel_height, kernel_width = kernels.shape[-2:]
    figure.suptitle(
        f"First 32 trained convolution kernels ({kernel_height} × {kernel_width})",
        fontsize=13,
    )
    _save_figure(figure, output_dir, "conv1_filters")


def _plot_architecture(output_dir: Path, architecture: str) -> None:
    """绘制共享分支、特征图尺寸及图像对评分流程。

    Args:
        output_dir (Path): 结构图输出目录。
        architecture (str): 待绘制的网络布局，可取 valid28、spatial28 或 paper105。

    Raises:
        ValueError: 布局名称没有对应的结构图。
    """
    if architecture == "valid28":
        stages = [
            "Image\n1 × 28 × 28",
            "Conv 5 × 5\n64 × 24 × 24\nPool\n64 × 12 × 12",
            "Conv 3 × 3\n128 × 10 × 10\nPool\n128 × 5 × 5",
            "Conv 2 × 2\n128 × 4 × 4\nPool\n128 × 2 × 2",
            "Conv 2 × 2\n256 × 1 × 1",
            "Flatten / FC\nSigmoid\n4,096 features",
        ]
        convolution_note = "Conv: ReLU, stride 1, no padding. Pool: 2 × 2, stride 2, floor."
    elif architecture == "spatial28":
        stages = [
            "Image\n1 × 28 × 28",
            "Conv 5 × 5\n64 × 28 × 28\nPool\n64 × 14 × 14",
            "Conv 3 × 3\n128 × 14 × 14\nPool\n128 × 7 × 7",
            "Conv 3 × 3\n128 × 7 × 7\nPool\n128 × 3 × 3",
            "Conv 3 × 3\n256 × 3 × 3",
            "Flatten / FC\nSigmoid\n4,096 features",
        ]
        convolution_note = "Conv: ReLU, stride 1, zero padding (2, 1, 1, 1). Pool: 2 × 2, stride 2, floor."
    elif architecture == "paper105":
        stages = [
            "Image\n1 × 105 × 105",
            "Conv 10 × 10\n64 × 96 × 96\nPool\n64 × 48 × 48",
            "Conv 7 × 7\n128 × 42 × 42\nPool\n128 × 21 × 21",
            "Conv 4 × 4\n128 × 18 × 18\nPool\n128 × 9 × 9",
            "Conv 4 × 4\n256 × 6 × 6",
            "Flatten / FC\nSigmoid\n4,096 features",
        ]
        convolution_note = "Conv: ReLU, stride 1, no padding. Pool: 2 × 2, stride 2, floor."
    else:
        raise ValueError(f"未定义网络结构的图形参数：{architecture}")

    figure = Figure(figsize=(7.7, 4.15))
    axis = figure.add_axes([0.025, 0.055, 0.95, 0.89])
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 61)
    axis.set_axis_off()

    axis.text(0.5, 58, "(a) Shared CNN for one image", fontsize=11, fontweight="bold")
    for index, label in enumerate(stages):
        x = 0.5 + 16.8 * index
        _diagram_node(axis, x, 42.5, 15, 12.5, label)
        if index < len(stages) - 1:
            _diagram_arrow(axis, (x + 15, 48.75), (x + 16.8, 48.75))
    axis.text(0.5, 38.2, convolution_note, fontsize=9)
    axis.text(0.5, 32.7, "(b) Siamese verification", fontsize=11, fontweight="bold")
    branches = [(23, "Image x₁", "h₁", 20.25), (9, "Image x₂", "h₂", 19.25)]
    for y, image_label, embedding, merge_y in branches:
        _diagram_node(axis, 0.5, y, 10.5, 7.5, image_label)
        _diagram_arrow(axis, (11, y + 3.75), (14, y + 3.75))
        _diagram_node(axis, 14, y, 15, 7.5, "Shared CNN")
        _diagram_arrow(axis, (29, y + 3.75), (32, y + 3.75))
        _diagram_node(axis, 32, y, 10, 7.5, embedding)
        _diagram_arrow(axis, (42, y + 3.75), (46.5, merge_y))
    axis.plot([21.5, 21.5], [16.5, 23], linestyle="--", linewidth=0.9, color=BLUE)
    axis.text(20.2, 19.75, "tied weights", ha="right", va="center", fontsize=8, color=BLUE)
    _diagram_node(axis, 46.5, 16, 17.5, 7.5, "Elementwise\n|h₁ − h₂|", fill="#f7f5ee")
    _diagram_arrow(axis, (64, 19.75), (67, 19.75))
    _diagram_node(axis, 67, 16, 14, 7.5, "Learned αⱼ\nweighted sum", fill="#f7f5ee")
    _diagram_arrow(axis, (81, 19.75), (84, 19.75))
    _diagram_node(axis, 84, 16, 15.5, 7.5, "Sigmoid\nSame-class p", fill="#f7f5ee")
    axis.text(0.5, 3, "Training uses BCEWithLogitsLoss on the weighted sum. Testing selects the candidate with maximum p.", fontsize=9)
    _save_figure(figure, output_dir, "siamese_architecture")


def render_figures(run_dir: Path, corpus_images: Tensor, model: nn.Module) -> None:
    """读取运行结果，导出四组 SVG 和 PNG 图件。

    Args:
        run_dir (Path): 包含 history.csv 和 predictions.json 的运行目录。
        corpus_images (Tensor): 按预测记录所用索引排列的预处理图像。
        model (nn.Module): 已载入最佳验证权重的孪生网络。
    """
    output_dir = run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context(FIGURE_STYLE):
        _plot_history(run_dir / "history.csv", output_dir)
        _plot_episode(run_dir / "predictions.json", output_dir, corpus_images)
        _plot_conv1_filters(model, output_dir)
        _plot_architecture(output_dir, model.backbone.architecture)
