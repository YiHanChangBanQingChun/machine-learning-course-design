"""输出常规分类网络、逐轮曲线和闭集常见混淆图。"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from textwrap import fill

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import torch

from ..common.backbone import ARCHITECTURE_IMAGE_SIZES
from ..common.data import read_image
from ..common.figures import (
    BLUE, FIGURE_STYLE, RUST, diagram_arrow, diagram_node, draw_glyph,
    encoder_canvas, plot_learning_curves, read_history, read_json, save_figure,
)


def plot_architecture(output_dir: Path, architecture: str, embedding_dim: int) -> None:
    """展示两种划分共同使用的分类器结构和不同的预测路径。

    Args:
        output_dir (Path): 已创建的结构图输出目录。
        architecture (str): 共享 CNN 的输入尺寸和卷积布局。
        embedding_dim (int): 分类头前的特征维数。
    """
    with rc_context(FIGURE_STYLE):
        projection = f"Flatten / FC\nReLU\n{embedding_dim:,} features"
        figure, axis = encoder_canvas(architecture, projection, "(a) CNN feature extractor")
        axis.text(0.5, 41, "(b) Training and evaluation", fontsize=11, fontweight="bold")
        diagram_node(axis, 0.5, 20, 17.5, 10, "CNN features")
        diagram_arrow(axis, (18, 26), (23, 33.5))
        diagram_node(axis, 23, 29, 23, 9, "L2 normalization")
        diagram_arrow(axis, (46, 33.5), (52, 33.5))
        diagram_node(axis, 52, 28, 47, 11, "Protocol 1 · 20-way 1-shot\nEuclidean nearest candidate")
        diagram_arrow(axis, (18, 24), (23, 16.5))
        diagram_node(axis, 23, 11.5, 23, 10, "Linear head\n964 or 1,623 logits", fill="#f7f5ee")
        diagram_arrow(axis, (46, 16.5), (52, 16.5))
        diagram_node(axis, 52, 11, 47, 11, "Protocol 2 · Closed-set test\nSelect class with highest logit")
        diagram_arrow(axis, (46, 13), (52, 5))
        diagram_node(axis, 52, 1, 47, 8, "Training (both): cross-entropy with class label", fill="#f7f5ee")
        save_figure(figure, output_dir, "classifier_architecture")


def plot_closed_set_confusions(
    output_dir: Path, trials: list[dict], data_dir: Path, architecture: str, *, image_size: int | None = None,
) -> None:
    """绘制测试集中频数最高的有向错分类对及真实字符图像。

    Args:
        output_dir (Path): 混淆图写入的目录。
        trials (list[dict]): 含每张测试图路径、真实类别和预测类别的记录。
        data_dir (Path): Omniglot 根目录或其上一级数据目录。
        architecture (str): 用于查找默认图像边长的编码器布局。
        image_size (int | None): 可选的图像边长覆盖值，单位为像素。
    """
    frequencies = Counter()
    totals = Counter()
    examples = {}
    references = {}
    for trial in trials:
        target = trial["target_class"]
        prediction = trial["predicted_class"]
        image_path = trial["image_path"]
        totals[target] += 1
        references.setdefault(target, image_path)
        if target != prediction:
            pair = (target, prediction)
            frequencies[pair] += 1
            examples.setdefault(pair, image_path)

    # 相同频数按类别名排序，以便多次出图使用同一批错例。
    top_pairs = sorted(frequencies, key=lambda pair: (-frequencies[pair], pair))[:4]
    if not top_pairs:
        figure = Figure(figsize=(7.2, 1.6))
        figure.text(0.5, 0.58, "Closed-set test · No misclassified images", ha="center", fontsize=12)
        figure.text(0.5, 0.34, f"Evaluated images: {len(trials):,}", ha="center")
        save_figure(figure, output_dir, "closed_set_confusions")
        return

    if data_dir.name == "omniglot-py":
        dataset = data_dir
    else:
        dataset = data_dir / "omniglot-py"
    if image_size is None:
        image_size = ARCHITECTURE_IMAGE_SIZES[architecture]
    figure = Figure(figsize=(7.2, 1.37 * len(top_pairs) + 1), layout="constrained")
    error_count = sum(frequencies.values())
    figure.suptitle(f"Closed-set confusions · {error_count:,} errors / {len(trials):,} test images", fontsize=12)
    axes = figure.subplots(len(top_pairs), 3, squeeze=False, gridspec_kw={"width_ratios": [1, 1, 2.5]})
    max_count = max(totals[target] for target, _ in top_pairs)
    for row, (target, prediction) in enumerate(top_pairs):
        target_axis, reference_axis, count_axis = axes[row]
        for axis, relative_path, label, color in (
            (target_axis, examples[(target, prediction)], target, BLUE),
            (reference_axis, references[prediction], prediction, RUST),
        ):
            pixels = read_image(dataset / relative_path, image_size)
            draw_glyph(axis, torch.from_numpy(pixels))
            axis.set_xlabel(fill(label.replace("_", " ").replace("/", " / "), width=25), color=color, fontsize=8)
        if row == 0:
            target_axis.set_title("Misclassified\nimage")
            reference_axis.set_title("Predicted class\nexample")
            count_axis.set_title("Errors / true-class test images", loc="left")
        count = frequencies[(target, prediction)]
        total = totals[target]
        count_axis.barh(0, total, height=0.45, color="#edf4f8", edgecolor=BLUE, linewidth=0.65)
        count_axis.barh(0, count, height=0.45, color=RUST)
        count_axis.set_xlim(0, max_count * 1.4)
        count_axis.set_ylim(-0.65, 0.65)
        count_axis.text(total + max_count * 0.07, 0, f"{count} / {total}", va="center")
        count_axis.set_yticks([])
        count_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        count_axis.spines[["top", "right", "left"]].set_visible(False)
        if row == len(top_pairs) - 1:
            count_axis.set_xlabel("Test images (count)")
    save_figure(figure, output_dir, "closed_set_confusions")


def render_figures(
    run_dir: Path, data_dir: Path, *, architecture_plotter: Callable[[Path, str, int], None] = plot_architecture,
    image_size: int | None = None,
) -> None:
    """绘制训练记录。更换编码器的实验可传入其结构图和图像边长。

    Args:
        run_dir (Path): 包含训练历史、模型配置和验证记录的运行目录。
        data_dir (Path): 读取典型错例原图时使用的数据路径。
        architecture_plotter (Callable[[Path, str, int], None]): 接收输出目录、布局名称和特征维数的结构图函数。
        image_size (int | None): 可选的混淆图图像边长覆盖值。

    Raises:
        ValueError: 已保存的测试预测与闭集协议不一致或缺少测试样本。
    """
    config = read_json(run_dir / "config.json")
    validation = read_json(run_dir / "validation.json")
    history = read_history(run_dir)
    protocol = config["protocol"]
    predictions_path = run_dir / "predictions.json"
    predictions = None
    if protocol == "closed-set" and predictions_path.is_file():
        predictions = read_json(predictions_path)
        if predictions["protocol"] != protocol or not predictions["trials"]:
            raise ValueError(f"预测记录与闭集配置不符，或缺少测试样本：{predictions_path}")
    output_dir = run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    architecture_plotter(output_dir, config["architecture"], config["embedding_dim"])
    with rc_context(FIGURE_STYLE):
        losses = [("train_loss", "Training")]
        if protocol == "closed-set":
            losses.append(("validation_loss", "Validation"))
            accuracies = [("validation_accuracy", "Validation"), ("train_accuracy", "Training")]
        else:
            # 闭集分类头训练准确率与新类最近邻准确率对应两个目标。
            accuracies = [("validation_accuracy", "Validation · 20-way one-shot")]
        plot_learning_curves(output_dir, history, validation, "Cross-entropy", losses, accuracies)
        if predictions is not None:
            plot_closed_set_confusions(
                output_dir, predictions["trials"], data_dir, config["architecture"], image_size=image_size,
            )
        elif protocol == "closed-set":
            print("闭集混淆图需要 evaluate 生成的 predictions.json。")
