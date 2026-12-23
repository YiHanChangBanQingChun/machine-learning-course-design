"""与任务 1 一致的论文制图样式与绘图工具。"""

import csv
import json
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from torch import Tensor

# 定义颜色常量，便于在图件中统一使用。
BLUE = "#164868"
RUST = "#ad4e25"
INK = "#1d252b"
GRID = "#dedede"

FIGURE_STYLE = {
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "text.color": INK,
    "svg.fonttype": "none",
}


def save_figure(figure: Figure, output_dir: Path, name: str) -> None:
    """将图件导出为白底 SVG 和 300 dpi PNG。

    Args:
        figure (Figure): 待导出的 Matplotlib 图件。
        output_dir (Path): 已创建的图件输出目录。
        name (str): 不含扩展名的输出文件名。
    """
    figure.savefig(output_dir / f"{name}.svg", facecolor="white")
    figure.savefig(output_dir / f"{name}.png", dpi=300, facecolor="white")


def draw_glyph(axis: Axes, pixels: Tensor) -> None:
    """在已有坐标轴上绘制白底黑字的字符图像。

    Args:
        axis (Axes): 接收图像及边框的 Matplotlib 坐标轴。
        pixels (Tensor): 形状为 (1, H, W) 的灰度张量，亮像素表示笔画。
    """
    image = pixels.detach().cpu().squeeze().numpy()
    axis.imshow(image, cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.6)


def select_example_trial(trials: list[dict]) -> tuple[int, dict]:
    """从原顺序选择第一个错例。所有预测均正确时选第一题。
    Args:
        trials (list[dict]): 按测试顺序排列的逐题预测记录。
    Returns:
        tuple[int, dict]: 题目的零基位置和对应记录。
    """
    if not trials:
        raise ValueError("逐题归档中没有可绘制的记录")
    for index, trial in enumerate(trials):
        if trial["target"] != trial["prediction"]:
            return index, trial
    first_trial = trials[0]
    return 0, first_trial


def plot_one_shot_episode(
    output_dir: Path,
    trial_index: int,
    trial: dict,
    query_image: Tensor,
    support_images: list[Tensor],
    candidate_scores: list[float],
    score_label: str,
) -> None:
    """用任务 1 的布局绘制一张查询图、20 张候选图及归档得分。
    Args:
        output_dir (Path): 图件输出目录。
        trial_index (int): 该题在测试归档中的零基位置。
        trial (dict): 归档中的字母表、书写编号、真实及预测候选位置。
        query_image (Tensor): 送入模型预处理后的查询图。
        support_images (list[Tensor]): 按原题顺序排列的支持图。
        candidate_scores (list[float]): 与支持图顺序一致的归档得分。
        score_label (str): 图注中用于区分同类概率与相似度的说明。
    """
    figure = Figure(figsize=(7.3, 5.0))
    # 左侧跨四行显示查询图，右侧每行排列五张候选图。
    grid = figure.add_gridspec(
        4, 6, left=0.065, right=0.97, bottom=0.15, top=0.83,
        width_ratios=[1.25, 1, 1, 1, 1, 1], wspace=0.28, hspace=0.62,
    )
    query_axis = figure.add_subplot(grid[:, 0])
    draw_glyph(query_axis, query_image)
    query_drawer = trial["query_drawer"]
    support_drawer = trial["support_drawer"]
    query_axis.set_title(f"Query\nDrawer {query_drawer}", fontsize=10, pad=5)
    target = trial["target"]
    prediction = trial["prediction"]
    candidates = zip(support_images, candidate_scores, strict=True)
    for support_position, (support_image, score) in enumerate(candidates):
        row, column = divmod(support_position, 5)
        axis = figure.add_subplot(grid[row, column + 1])
        draw_glyph(axis, support_image)
        display_index = support_position + 1
        axis.set_title(f"{display_index:02d} · {score:.4f}", fontsize=8, pad=3)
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
        0.5, 0.032, f"Candidate labels show index and {score_label}.",
        ha="center", color=INK, fontsize=9,
    )
    save_figure(figure, output_dir, "one_shot_episode")


def plot_conv1_filters(weights: Tensor, output_dir: Path) -> None:
    """沿用任务 1 的 4×8 网格和对称色标绘制首层卷积核。
    Args:
        weights (Tensor): 首层卷积权重张量。
        output_dir (Path): 图件输出目录。
    """
    kernels = weights.detach().cpu()[:32, 0]
    kernel_count = len(kernels)
    scale = float(kernels.abs().max())
    if scale == 0.0:
        scale = 1.0
    figure = Figure(figsize=(7.2, 3.8), layout="constrained")
    axes = figure.subplots(4, 8)
    for index, axis in enumerate(axes.flat):
        axis.set_axis_off()
        if index >= kernel_count:
            continue
        kernel = kernels[index].numpy()
        kernel_image = axis.imshow(
            kernel, cmap="RdBu_r", vmin=-scale, vmax=scale, interpolation="nearest",
        )
    colorbar = figure.colorbar(kernel_image, ax=axes, shrink=0.81, pad=0.024)
    colorbar.set_label("Weight")
    kernel_height, kernel_width = kernels.shape[-2:]
    figure.suptitle(
        f"First {kernel_count} trained convolution kernels ({kernel_height} × {kernel_width})",
        fontsize=13,
    )
    save_figure(figure, output_dir, "conv1_filters")


def diagram_node(
    axis: Axes, x: float, y: float, width: float, height: float, label: str,
    fill: str = "#edf4f8", font_size: float = 8.1,
) -> None:
    """在结构图上绘制一个矩形节点及其居中标签。

    Args:
        axis (Axes): 结构图的 Matplotlib 坐标轴。
        x (float): 节点左下角的横坐标。
        y (float): 节点左下角的纵坐标。
        width (float): 节点宽度，以坐标轴的数据单位表示。
        height (float): 节点高度，以坐标轴的数据单位表示。
        label (str): 显示在节点内的标签，允许多行。
        fill (str): Matplotlib 支持的填充颜色。
        font_size (float): 标签字号，单位为磅。
    """
    node = Rectangle(
        (x, y), width, height, facecolor=fill, edgecolor=BLUE, linewidth=0.75,
    )
    axis.add_patch(node)
    axis.text(
        x + width / 2, y + height / 2, label,
        ha="center", va="center", fontsize=font_size, color=INK, linespacing=1.45,
    )


def diagram_arrow(axis: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    """在结构图上用箭头连接两个指定位置。

    Args:
        axis (Axes): 结构图的 Matplotlib 坐标轴。
        start (tuple[float, float]): 箭头起点的数据坐标。
        end (tuple[float, float]): 箭头终点的数据坐标。
    """
    axis.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8, "shrinkA": 0, "shrinkB": 0},
    )


def read_json(path: Path) -> dict:
    """读取已保存的运行记录。
    Args:
        path (Path): JSON 归档路径。
    Returns:
        dict: 解析后的记录字典。
    """
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    return values


def read_history(run_dir: Path, filename: str = "history.csv") -> list[dict[str, str]]:
    """读取逐轮或逐检查点日志，确保至少有一条训练记录。
    Args:
        run_dir (Path): 运行归档目录。
        filename (str): 日志文件名。
    Returns:
        list[dict[str, str]]: 按训练顺序排列的逐轮记录。
    """
    with (run_dir / filename).open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    if not history:
        raise ValueError(f"找不到完整训练轮次：{run_dir}")
    return history


def finish_axis(axis: Axes) -> None:
    """使用与任务 1 一致的横向细网格和轴线。
    Args:
        axis (Axes): 待设置网格的 Matplotlib 坐标轴。
    """
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_epoch_series(
    axis: Axes, history: list[dict[str, str]], series: list[tuple[str, str]], scale: float = 1.0,
) -> None:
    """按顺序绘制一或两条逐轮曲线，用颜色和线型共同区分。
    Args:
        axis (Axes): 待绘制曲线的坐标轴。
        history (list[dict[str, str]]): 逐轮训练日志。
        series (list[tuple[str, str]]): 日志列名与图例文字的配对。
        scale (float): 纵轴数值的缩放系数。
    """
    epochs = [int(row["epoch"]) for row in history]
    for (column, label), color, line_style in zip(series, (BLUE, RUST), ("-", "--")):
        values = [float(row[column]) * scale for row in history]
        axis.plot(epochs, values, color=color, linestyle=line_style, label=label, marker=".")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(epochs) == 1:
        axis.set_xticks(epochs)
    finish_axis(axis)


def plot_learning_curves(
    output_dir: Path,
    history: list[dict[str, str]],
    validation: dict,
    loss_label: str,
    losses: list[tuple[str, str]],
    accuracies: list[tuple[str, str]],
    best_color: str = BLUE,
    best_label: str = "",
) -> None:
    """分上下两栏展示损失和准确率，并用实际选模记录标出验证最优点。
    Args:
        output_dir (Path): 图件输出目录。
        history (list[dict[str, str]]): 逐轮训练日志。
        validation (dict): 按验证结果选出的检查点记录。
        loss_label (str): 损失子图的纵轴标题。
        losses (list[tuple[str, str]]): 损失列名与图例文字的配对。
        accuracies (list[tuple[str, str]]): 准确率列名与图例文字的配对。
        best_color (str): 选模标记点的颜色。
        best_label (str): 附加在选模图例后的说明文字。
    """
    figure = Figure(figsize=(7.2, 4.9), layout="constrained")
    loss_axis, accuracy_axis = figure.subplots(2, 1, sharex=True)
    plot_epoch_series(loss_axis, history, losses)
    plot_epoch_series(accuracy_axis, history, accuracies, scale=100)
    best_epoch = validation["best_epoch"]
    if "accuracy" in validation:
        best_accuracy = validation["accuracy"]
    else:
        best_accuracy = validation["one_shot_accuracy"]
    accuracy_axis.scatter(
        best_epoch, 100 * best_accuracy, s=35, color=best_color,
        edgecolors="white", linewidths=0.7, zorder=5,
        label=f"Selected epoch ({best_epoch}){best_label}",
    )
    loss_axis.set_title("(a) Loss", loc="left")
    loss_axis.set_ylabel(loss_label)
    accuracy_axis.set_title("(b) Accuracy", loc="left")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy (%)")
    for axis in (loss_axis, accuracy_axis):
        axis.legend(frameon=False)
    save_figure(figure, output_dir, "training_curves")


def encoder_canvas(architecture: str, projection: str, heading: str) -> tuple[Figure, Axes]:
    """绘制公共卷积结构上栏，预留任务专属的数据流区域。
    Args:
        architecture (str): 骨干布局名称。
        projection (str): 任务专属的末端投影说明。
        heading (str): 结构图标题。
    Returns:
        tuple[Figure, Axes]: 已绘制公共上栏的图件和坐标轴。
    """
    layouts = {
        "spatial28": (
            "Image\n1 × 28 × 28",
            "Conv 5 × 5\n64 × 28 × 28\nPool\n64 × 14 × 14",
            "Conv 3 × 3\n128 × 14 × 14\nPool\n128 × 7 × 7",
            "Conv 3 × 3\n128 × 7 × 7\nPool\n128 × 3 × 3",
            "Conv 3 × 3\n256 × 3 × 3",
        ),
        "paper81": (
            "Image\n1 × 81 × 81",
            "Conv 10 × 10\n64 × 72 × 72\nPool\n64 × 36 × 36",
            "Conv 7 × 7\n128 × 30 × 30\nPool\n128 × 15 × 15",
            "Conv 4 × 4\n128 × 12 × 12\nPool\n128 × 6 × 6",
            "Conv 4 × 4\n256 × 3 × 3",
        ),
        "paper105": (
            "Image\n1 × 105 × 105",
            "Conv 10 × 10\n64 × 96 × 96\nPool\n64 × 48 × 48",
            "Conv 7 × 7\n128 × 42 × 42\nPool\n128 × 21 × 21",
            "Conv 4 × 4\n128 × 18 × 18\nPool\n128 × 9 × 9",
            "Conv 4 × 4\n256 × 6 × 6",
        ),
    }
    stages = (*layouts[architecture], projection)
    if architecture == "spatial28":
        padding = "padding (2, 1, 1, 1)"
    else:
        padding = "no padding"
    figure = Figure(figsize=(7.7, 4.65))
    axis = figure.add_axes([0.025, 0.04, 0.95, 0.92])
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 70)
    axis.set_axis_off()
    axis.text(0.5, 67, heading, fontsize=11, fontweight="bold")
    for index, stage in enumerate(stages):
        x = 0.5 + 16.8 * index
        diagram_node(axis, x, 50.5, 15, 13, stage)
        if index < len(stages) - 1:
            diagram_arrow(axis, (x + 15, 57), (x + 16.8, 57))
    axis.text(0.5, 46.5, f"Conv: ReLU, stride 1, {padding}. Pool: 2 × 2, stride 2, floor.", fontsize=9)
    return figure, axis

