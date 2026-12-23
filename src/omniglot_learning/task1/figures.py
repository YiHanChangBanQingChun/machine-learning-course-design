"""导出训练曲线、真实测试轮次、卷积核和网络结构图。"""

import csv
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch import Tensor, nn

from ..common.backbone import ARCHITECTURE_IMAGE_SIZES, PAPER_STAGE_SIZES
from ..common.figures import (
    BLUE, FIGURE_STYLE, GRID, RUST,
    diagram_arrow as _diagram_arrow,
    diagram_node as _diagram_node,
    plot_conv1_filters, plot_one_shot_episode, read_json, select_example_trial,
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
    """用任务 1 归档中的输入图像及同类概率绘制代表测试题。
    Args:
        predictions_path (Path): 逐题预测归档路径。
        output_dir (Path): 图件输出目录。
        corpus_images (Tensor): 与归档索引对应的图像库张量。
    """
    predictions = read_json(predictions_path)
    trial_index, trial = select_example_trial(predictions["trials"])
    query_image = corpus_images[trial["query_index"]]
    support_images = [corpus_images[index] for index in trial["support_indices"]]
    plot_one_shot_episode(
        output_dir, trial_index, trial, query_image, support_images,
        trial["probabilities"], "predicted same-class probability",
    )


def _plot_conv1_filters(model: nn.Module, output_dir: Path) -> None:
    """绘制 Koch 编码器第一层卷积的前 32 个核。
    Args:
        model (nn.Module): 已加载最佳权重的孪生网络。
        output_dir (Path): 图件输出目录。
    """
    plot_conv1_filters(model.backbone.conv1.weight, output_dir)


def _plot_architecture(output_dir: Path, architecture: str) -> None:
    """绘制共享分支、特征图尺寸及图像对评分流程。

    Args:
        output_dir (Path): 结构图输出目录。
        architecture (str): 待绘制的网络布局，由任务 1 的编码器预设指定。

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
    elif architecture in ("spatial28", "spatial32"):
        size = ARCHITECTURE_IMAGE_SIZES[architecture]
        pool_1_size = size // 2
        pool_2_size = pool_1_size // 2
        pool_3_size = pool_2_size // 2
        stages = [
            f"Image\n1 × {size} × {size}",
            f"Conv 5 × 5\n64 × {size} × {size}\nPool\n64 × {pool_1_size} × {pool_1_size}",
            f"Conv 3 × 3\n128 × {pool_1_size} × {pool_1_size}\nPool\n128 × {pool_2_size} × {pool_2_size}",
            f"Conv 3 × 3\n128 × {pool_2_size} × {pool_2_size}\nPool\n128 × {pool_3_size} × {pool_3_size}",
            f"Conv 3 × 3\n256 × {pool_3_size} × {pool_3_size}",
            "Flatten / FC\nSigmoid\n4,096 features",
        ]
        convolution_note = "Conv: ReLU, stride 1, zero padding (2, 1, 1, 1). Pool: 2 × 2, stride 2, floor."
    elif architecture in PAPER_STAGE_SIZES:
        size = ARCHITECTURE_IMAGE_SIZES[architecture]
        conv_1, pool_1, conv_2, pool_2, conv_3, pool_3, conv_4 = PAPER_STAGE_SIZES[architecture]
        stages = [
            f"Image\n1 × {size} × {size}",
            f"Conv 10 × 10\n64 × {conv_1} × {conv_1}\nPool\n64 × {pool_1} × {pool_1}",
            f"Conv 7 × 7\n128 × {conv_2} × {conv_2}\nPool\n128 × {pool_2} × {pool_2}",
            f"Conv 4 × 4\n128 × {conv_3} × {conv_3}\nPool\n128 × {pool_3} × {pool_3}",
            f"Conv 4 × 4\n256 × {conv_4} × {conv_4}",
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
    axis.text(
        0.5, 3,
        "Training uses BCEWithLogitsLoss on the weighted sum. Testing selects the candidate with maximum p.",
        fontsize=9,
    )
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
