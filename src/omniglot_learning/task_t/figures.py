"""绘制任务 4 闭集编码器对照的结构图、训练曲线与典型错例。"""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from ..common.figures import FIGURE_STYLE, diagram_arrow, diagram_node, read_json, save_figure
from ..task4.figures import plot_architecture as plot_cnn_architecture
from ..task4.figures import render_figures as render_classifier_figures
from .model import (
    CONV_SEQ_POOL_ARCHITECTURE,
    CONV_STEM_ARCHITECTURES,
    CONV_STEM_CHANNELS,
    CONV_STEM_FIRST_STRIDE,
    MEAN_POOL_ARCHITECTURES,
    NUM_HEADS,
    PATCH_SIZE,
    VIT81_ARCHITECTURES,
    vit_feedforward_dim,
    vit_image_size,
    vit_layout,
    vit_stem_summary,
)


def plot_architecture(output_dir: Path, architecture: str, embedding_dim: int) -> None:
    """根据运行记录的编码器类型绘制分类网络结构图。

    Args:
        output_dir (Path): 已创建的图件输出目录。
        architecture (str): 归档中的 CNN 或 ViT 布局名，决定图像入口和最终读出。
        embedding_dim (int): 分类头输入的特征维数。
    """
    if architecture == "spatial28":
        plot_cnn_architecture(output_dir, architecture, embedding_dim)
        return
    num_layers, second_conv_stride, patches_per_side = vit_layout(architecture)
    patch_count = patches_per_side * patches_per_side
    projection = f"Patch projection\n{PATCH_SIZE} × {PATCH_SIZE} patches\n{patch_count} patch tokens"
    if architecture in VIT81_ARCHITECTURES:
        projection = vit_stem_summary(architecture)
    elif architecture in CONV_STEM_ARCHITECTURES:
        strides = f"{CONV_STEM_FIRST_STRIDE}, {second_conv_stride}"
        grid = f"{patches_per_side} × {patches_per_side}"
        projection = f"2 × 3×3 conv\nStrides {strides} · {grid}\n1 → {CONV_STEM_CHANNELS} → {embedding_dim}"
    readout = "Read [CLS]"
    if architecture in MEAN_POOL_ARCHITECTURES:
        readout = f"Mean of {patch_count} patches"
    elif architecture == CONV_SEQ_POOL_ARCHITECTURE:
        readout = f"SeqPool of {patch_count} patches"
    image_size = vit_image_size(architecture)
    feedforward_dim = vit_feedforward_dim(architecture)
    stages = (
        f"Grayscale image\n1 × {image_size} × {image_size}",
        projection,
        f"Input sequence\n[CLS] + {patch_count} patches\n+ position vectors",
        f"Transformer encoder\n{num_layers} blocks · {NUM_HEADS} heads\nMLP width {feedforward_dim}",
        f"{readout}\nLayerNorm + ReLU\n{embedding_dim} features",
    )

    with rc_context(FIGURE_STYLE):
        figure = Figure(figsize=(7.7, 4.65))
        axis = figure.add_axes([0.025, 0.04, 0.95, 0.92])
        axis.set_xlim(0, 100)
        axis.set_ylim(0, 70)
        axis.set_axis_off()

        # 上栏按单张图的前向次序展示编码器，标出 token 数和最终特征维数。
        axis.text(0.5, 67, "(a) Vision Transformer feature extractor", fontsize=11, fontweight="bold")
        for index, stage in enumerate(stages):
            x = 0.5 + 20 * index
            diagram_node(axis, x, 48.5, 18.5, 14, stage)
            if index < len(stages) - 1:
                diagram_arrow(axis, (x + 18.5, 55.5), (x + 20, 55.5))

        # 下栏保留任务 4 方式 2 的分类头和训练、测试路径。
        axis.text(0.5, 40, "(b) Closed-set training and prediction", fontsize=11, fontweight="bold")
        diagram_node(axis, 0.5, 18, 18.5, 11, f"{embedding_dim} features")
        diagram_arrow(axis, (19, 23.5), (25, 23.5))
        diagram_node(axis, 25, 18, 24, 11, "Linear classifier\n1,623 logits", fill="#f7f5ee")
        diagram_arrow(axis, (49, 26), (56, 30.5))
        diagram_node(axis, 56, 25, 43, 11, "Training · Cross-entropy\nwith the true character label")
        diagram_arrow(axis, (49, 21), (56, 15))
        diagram_node(axis, 56, 9.5, 43, 11, "Test · Direct prediction\nSelect the class with the highest logit")
        save_figure(figure, output_dir, "classifier_architecture")




def plot_encoder_figure(
    output_dir: Path, architecture: str, embedding_dim: int, save_name: str, title: str,
) -> None:
    """只绘制 ViT 编码器阶段，供任务 2 和任务 3 的共享编码器复用。

    Args:
        output_dir (Path): 已创建的图件输出目录。
        architecture (str): 归档中的 ViT 布局名。
        embedding_dim (int): 编码器输出的特征维数。
        save_name (str): 图件文件名（不含扩展名）。
        title (str): 图顶部说明文字，描述该任务的共享编码用途。
    """
    num_layers, second_conv_stride, patches_per_side = vit_layout(architecture)
    patch_count = patches_per_side * patches_per_side
    projection = f"Patch projection\n{PATCH_SIZE} × {PATCH_SIZE} patches\n{patch_count} patch tokens"
    if architecture in VIT81_ARCHITECTURES:
        projection = vit_stem_summary(architecture)
    elif architecture in CONV_STEM_ARCHITECTURES:
        strides = f"{CONV_STEM_FIRST_STRIDE}, {second_conv_stride}"
        grid = f"{patches_per_side} × {patches_per_side}"
        projection = f"2 × 3×3 conv\nStrides {strides} · {grid}\n1 → {CONV_STEM_CHANNELS} → {embedding_dim}"
    readout = "Read [CLS]"
    if architecture in MEAN_POOL_ARCHITECTURES:
        readout = f"Mean of {patch_count} patches"
    elif architecture == CONV_SEQ_POOL_ARCHITECTURE:
        readout = f"SeqPool of {patch_count} patches"
    image_size = vit_image_size(architecture)
    feedforward_dim = vit_feedforward_dim(architecture)
    stages = (
        f"Grayscale image\n1 × {image_size} × {image_size}",
        projection,
        f"Input sequence\n[CLS] + {patch_count} patches\n+ position vectors",
        f"Transformer encoder\n{num_layers} blocks · {NUM_HEADS} heads\nMLP width {feedforward_dim}",
        f"{readout}\nLayerNorm\n{embedding_dim} features",
    )
    with rc_context(FIGURE_STYLE):
        figure = Figure(figsize=(7.7, 2.9))
        axis = figure.add_axes([0.025, 0.04, 0.95, 0.9])
        axis.set_xlim(0, 100)
        axis.set_ylim(0, 40)
        axis.set_axis_off()
        axis.text(0.5, 36, title, fontsize=11, fontweight="bold")
        for index, stage in enumerate(stages):
            x = 0.5 + 20 * index
            diagram_node(axis, x, 12, 18.5, 15, stage)
            if index < len(stages) - 1:
                diagram_arrow(axis, (x + 18.5, 19.5), (x + 20, 19.5))
        save_figure(figure, output_dir, save_name)

def render_figures(run_dir: Path, data_dir: Path) -> None:
    """复用闭集分类的曲线和混淆图，并按编码器类型输出结构图。

    Args:
        run_dir (Path): 包含模型配置、训练历史和预测的闭集运行目录。
        data_dir (Path): 用于读取闭集错分图像的 Omniglot 数据根目录。
    """
    config = read_json(run_dir / "config.json")
    size = vit_image_size(config["architecture"])
    render_classifier_figures(run_dir, data_dir, architecture_plotter=plot_architecture, image_size=size)
