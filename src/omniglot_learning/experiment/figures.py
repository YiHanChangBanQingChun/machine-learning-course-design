"""按课程统一样式导出同字母表扩展的模型和实验图件。"""

from pathlib import Path

import torch
from matplotlib import rc_context
from matplotlib.figure import Figure

from omniglot_learning.common.data import ORIGINAL_IMAGE_SIZE, read_image
from omniglot_learning.common.figures import (
    BLUE, FIGURE_STYLE, GRID, RUST, diagram_arrow, diagram_node, finish_axis,
    plot_conv1_filters, plot_learning_curves, plot_one_shot_episode, read_history,
    read_json, save_figure, select_example_trial,
)

from .data import IMAGE_SIZE, center_ink

VIEW_LABELS = {
    "single": "Single view",
    "three": "Three small-angle views",
    "quarter": "Four quarter-turn views",
    "quarter-three": "Quarter turns + small angles",
}


def plot_architecture(output_dir: Path, config: dict) -> None:
    """按归档的输入尺寸、通道宽度和评分分支绘制网络结构图。
    Args:
        output_dir (Path): 图件输出目录。
        config (dict): 已归档的模型与训练配置。
    """
    image_size = config.get("image_size", IMAGE_SIZE)
    width = config["width"]
    middle_width = 2 * width
    coarse_width = 3 * width
    grid_size = image_size // 8
    grid_positions = grid_size * grid_size
    stem_size = image_size // 2
    middle_size = image_size // 4
    local_weight = config.get("local_weight", 0.0)

    figure = Figure(figsize=(7.7, 4.65))
    axis = figure.add_axes([0.025, 0.045, 0.95, 0.92])
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    axis.set_axis_off()
    axis.text(0.5, 96, "(a) Shared multi-scale CNN for one image", fontsize=11, fontweight="bold")
    stages = (
        (0.5, 15, f"Image\n1 × {image_size} × {image_size}"),
        (19, 16, f"Stem, stride 2\n{width} × {stem_size} × {stem_size}"),
        (38, 16, f"Fine residual\n{width} × {stem_size} × {stem_size}"),
        (57, 16, f"Middle residual\n{middle_width} × {middle_size} × {middle_size}"),
        (76, 22, f"Coarse residual\n{coarse_width} × {grid_size} × {grid_size}"),
    )
    for index, (left, node_width, label) in enumerate(stages):
        diagram_node(axis, left, 80, node_width, 12, label)
        if index > 0:
            previous_left, previous_width, _ = stages[index - 1]
            diagram_arrow(axis, (previous_left + previous_width, 86), (left, 86))

    # 中尺度经 1×1 投影和池化，粗尺度仅投影，两支在通道维拼接。
    diagram_arrow(axis, (65, 80), (65, 74))
    diagram_node(axis, 55, 62, 20, 12, f"1 × 1 + avg pool\n{width} × {grid_size} × {grid_size}")
    diagram_arrow(axis, (87, 80), (87, 74))
    diagram_node(axis, 77, 62, 21, 12, f"1 × 1 projection\n{middle_width} × {grid_size} × {grid_size}")
    diagram_arrow(axis, (65, 62), (71, 57))
    diagram_arrow(axis, (87, 62), (81, 57))
    diagram_node(axis, 55, 47, 43, 10, f"Channel concatenation: {coarse_width} × {grid_size} × {grid_size}")
    axis.text(0.5, 71, "Residual shortcut uses a projection", fontsize=9)
    axis.text(0.5, 66, "when channels or spatial size change.", fontsize=9)

    axis.text(0.5, 40, "(b) Pair scoring and 20-way prediction", fontsize=11, fontweight="bold")
    diagram_node(axis, 0.5, 22, 17, 13, "Query and\n20 support images")
    diagram_arrow(axis, (17.5, 28.5), (21, 28.5))
    diagram_node(axis, 21, 22, 18, 13, "Shared CNN\n+ aligned grid")
    diagram_arrow(axis, (39, 30), (43, 32))
    diagram_node(axis, 43, 28, 23, 10, "Global cosine $s_g$\n256-D unit vectors")
    if local_weight:
        diagram_arrow(axis, (39, 26), (43, 20))
        local_label = f"Local score $s_l$\n{grid_positions} positions × 48-D"
        if config.get("learned_relation"):
            local_label = f"Local + relation $s_l$\n{grid_positions} positions × 48-D"
        diagram_node(axis, 43, 14, 23, 11, local_label)
        score_label = "Fused similarity\n" + r"$s=(1-\lambda)s_{g}+\lambda s_{l}$"
        diagram_arrow(axis, (66, 19.5), (70, 26))
    else:
        score_label = "Global similarity\n" + r"$s=s_{g}$"
    diagram_arrow(axis, (66, 33), (70, 30))
    diagram_node(axis, 70, 22, 17, 13, score_label, fill="#f7f5ee")
    diagram_arrow(axis, (87, 28.5), (90.5, 28.5))
    diagram_node(axis, 90.5, 22, 8, 13, "Top 1", fill="#f7f5ee")
    training_label = "Train: cross-entropy over 20 candidates."
    if config.get("aux_weight"):
        training_label = "Train: cross-entropy over 20 candidates, plus a weighted auxiliary cosine classifier."
    axis.text(0.5, 8, training_label, fontsize=8.5)
    axis.text(
        0.5, 3, "Test: average scores across quarter turns when enabled, then select the top candidate.", fontsize=8.5,
    )
    save_figure(figure, output_dir, "spatial_architecture")


def plot_accuracy_bars(
    output_dir: Path,
    rows: list[tuple[str, int, int]],
    heading: str,
    name: str,
    selected_label: str | None = None,
) -> None:
    """用百分比画柱长，右侧标出正确数和分母。

    如果已锁定正式测试视图，用课程图的锈红色标出该设置。
    Args:
        output_dir (Path): 图件输出目录。
        rows (list[tuple[str, int, int]]): 每项为标签、正确数和题目总数。
        heading (str): 子图标题。
        name (str): 不含扩展名的图件名称。
        selected_label (str | None): 正式测试锁定的视图标签，用于高亮。
    """
    figure_height = max(2.15, 1.05 + 0.34 * len(rows))
    figure = Figure(figsize=(7.2, figure_height), layout="constrained")
    axis = figure.subplots()
    for position, (label, correct, total) in enumerate(rows):
        accuracy = 100 * correct / total
        color = BLUE
        if label == selected_label:
            color = RUST
        axis.barh(position, accuracy, color=color, height=0.65)
        axis.text(104, position, f"{correct}/{total}", va="center", fontsize=8.5)
    labels = [label for label, _, _ in rows]
    axis.set_yticks(range(len(rows)), labels=labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 122)
    axis.set_xticks([0, 20, 40, 60, 80, 100])
    axis.set_xlabel("Accuracy (%)")
    axis.set_title(heading, loc="left")
    finish_axis(axis)
    axis.grid(False, axis="y")
    axis.grid(True, axis="x", linewidth=0.6, color=GRID)
    save_figure(figure, output_dir, name)


def plot_archived_episode(run_dir: Path, output_dir: Path, data_dir: Path, image_size: int) -> None:
    """从正式测试归档读取错例，只加载该题涉及的原始字符图。
    Args:
        run_dir (Path): 运行归档目录。
        output_dir (Path): 图件输出目录。
        data_dir (Path): 原始图像数据根目录。
        image_size (int): 绘制时归一化到的图像边长。
    """
    archive = read_json(run_dir / "predictions.json")
    trial_index, trial = select_example_trial(archive["trials"])
    image_root = data_dir
    if image_root.name != "omniglot-py":
        image_root = data_dir / "omniglot-py"

    # 归档中的路径从原始图像根目录起算。沿用训练和评估的墨迹归一化。
    paths = [trial["query_path"], *trial["support_paths"]]
    images = []
    for relative_path in paths:
        original = read_image(image_root / relative_path, ORIGINAL_IMAGE_SIZE)
        centered = center_ink(original, image_size)
        pixels = torch.from_numpy(centered)
        images.append(pixels)

    # 历史结果用 1 − similarity 保存距离，图中恢复原评分的方向。
    similarities = []
    for distance in trial["distances"]:
        similarities.append(1.0 - distance)
    plot_one_shot_episode(
        output_dir, trial_index, trial, images[0], images[1:], similarities, "pair similarity",
    )


def render_figures(run_dir: Path, data_dir: Path | None = None) -> Path:
    """从一组真实归档导出 SVG 和 PNG，返回图件目录。

    已完成的训练提供选模曲线、结构图和卷积核。视图对照及测试图
    仅在相应归档存在时绘制，因此探索组也可独立出图。
    Args:
        run_dir (Path): 运行归档目录。
        data_dir (Path | None): 原始数据的新位置；省略时使用归档配置中的路径。
    Returns:
        Path: 本次图件的输出目录。
    """
    config = read_json(run_dir / "config.json")
    history = read_history(run_dir)
    validation = read_json(run_dir / "validation.json")
    best_epoch = validation["epoch"]
    selection = {"best_epoch": best_epoch, "accuracy": validation["accuracy"]}
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != best_epoch or int(history[-1]["epoch"]) < best_epoch:
        raise ValueError("训练曲线、验证摘要与最佳权重的轮次不一致")

    metrics_path = run_dir / "metrics.json"
    metrics = {}
    if metrics_path.is_file():
        metrics = read_json(metrics_path)
        if metrics["epoch"] != best_epoch:
            raise ValueError("正式测试和最佳检查点的轮次不一致")

    output_dir = run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context(FIGURE_STYLE):
        plot_architecture(output_dir, config)
        loss_series = [("loss", "Training objective"), ("validation_loss", "Validation episode CE")]
        accuracy_series = [("train_accuracy", "Training episodes"), ("validation_accuracy", "Validation episodes")]
        plot_learning_curves(output_dir, history, selection, "Loss", loss_series, accuracy_series)
        stem_weights = checkpoint["model"]["stem.0.0.weight"]
        plot_conv1_filters(stem_weights, output_dir)

        # 对照必须来自同一个已选检查点和相同数量的验证题。
        views = []
        for view, label in VIEW_LABELS.items():
            path = run_dir / f"validation-{view}.json"
            result = {}
            if path.is_file():
                result = read_json(path)
            if view == "single" and not result:
                result = validation
            if not result:
                continue
            if result["epoch"] == best_epoch and result["queries"] == validation["queries"]:
                views.append((label, result["correct"], result["queries"]))
        if len(views) > 1:
            selected_label = VIEW_LABELS.get(metrics.get("views"))
            plot_accuracy_bars(
                output_dir, views, "Validation accuracy by inference view", "validation_views", selected_label,
            )

        predictions_path = run_dir / "predictions.json"
        if metrics:
            if not predictions_path.is_file():
                raise FileNotFoundError(predictions_path)
            if data_dir is None:
                data_dir = Path(config["data"])
            image_size = config.get("image_size", IMAGE_SIZE)
            plot_archived_episode(run_dir, output_dir, data_dir, image_size)
            alphabet_rows = []
            for alphabet, counts in sorted(metrics["by_alphabet"].items()):
                label = alphabet.replace("_", " ")
                alphabet_rows.append((label, counts["correct"], counts["queries"]))
            view_label = VIEW_LABELS[metrics["views"]]
            heading = f"Lake test accuracy by alphabet ({view_label.lower()})"
            plot_accuracy_bars(output_dir, alphabet_rows, heading, "test_alphabet_accuracy")
    return output_dir
