"""固定英文字体、物理图宽和高分辨率预览的统计图样式。"""

from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


# 颜色同时配合标记、线型或直接标注使用，便于灰度阅读。
BLUE = "#155476"
ORANGE = "#a44723"
GREEN = "#337458"
INK = "#202a33"
GREY = "#657482"
GRID = "#e1e6e9"
WIDTH = 165 / 25.4
FONT = "Times New Roman"


def configure_style(font_path: Path | None = None) -> str:
    """注册可用的 Times New Roman，并验证 Matplotlib 选中的字体。

    刻意指定字体的工作流需要报告真实字体是否存在。自定义字体路径可指向独立
    安装的 TTF，或保存同系列常规体与粗体的目录。
    Args:
        font_path (Path | None): 自定义字体文件或所在目录；省略时使用系统字体目录。
    Returns:
        str: Matplotlib 最终选中的字体文件路径。
    """

    local_fonts = Path("/System/Library/Fonts/Supplemental")
    if font_path is not None and not font_path.exists():
        raise ValueError(f"指定的字体路径不存在：{font_path}")
    if font_path is None and local_fonts.is_dir():
        font_path = local_fonts
    if font_path is not None and font_path.is_dir():
        for path in sorted(font_path.glob(f"{FONT}*.ttf")):
            font_manager.fontManager.addfont(path)
    elif font_path is not None:
        font_manager.fontManager.addfont(font_path)

    properties = font_manager.FontProperties(family=FONT)
    resolved = font_manager.findfont(properties, fallback_to_default=False)
    if font_manager.FontProperties(fname=resolved).get_name() != FONT:
        raise ValueError(f"绘图需要 {FONT}，可使用 --font-path 指定字体文件")
    matplotlib.rcParams.update({
        "font.family": FONT,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.default": "rm",
        "text.color": INK,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "svg.fonttype": "none",
        "svg.hashsalt": "omniglot-task5",
        "savefig.facecolor": "white",
    })
    return resolved


def save_figure(figure: Figure, output_dir: Path, name: str) -> None:
    """保留 SVG 可编辑文本与坐标，另存 300 dpi 的 PNG 预览。
    Args:
        figure (Figure): 要保存的图形对象。
        output_dir (Path): 输出目录。
        name (str): 图形文件名。
    """
    figure.savefig(output_dir / f"{name}.svg", metadata={"Date": None})
    figure.savefig(output_dir / f"{name}.png", dpi=300)
    plt.close(figure)
