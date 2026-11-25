"""从已有 Omniglot 实验归档生成任务 5 统计和论文图。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

def _add_figure_arguments(parser: argparse.ArgumentParser) -> None:
    """定义报告出图所需的归档、原图、输出和字体路径。
    Args:
        parser (argparse.ArgumentParser): 解析器对象。
    """
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="权重和实验日志目录")
    parser.add_argument("--data-dir", type=Path, default=Path("data/omniglot-py"), help="包含两份原始图片目录的数据根")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/report"), help="图件与统计文件输出目录")
    parser.add_argument("--font-path", type=Path, help="Times New Roman 字体文件，或包含该字体的目录")


def _add_comparison_arguments(parser: argparse.ArgumentParser) -> None:
    """定义顺序固定的基线、对照归档参数。
    Args:
        parser (argparse.ArgumentParser): 解析器对象。
    """
    parser.add_argument("baseline", type=Path, help="基线运行目录")
    parser.add_argument("candidate", type=Path, help="对照运行目录")


def task_main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """从统一入口执行任务 5 的制图或逐题统计。
    Args:
        argv (list[str] | None): 命令行参数列表。
        prog (str | None): 程序名称。
    """
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    figures = commands.add_parser("figures", help="从课程报告归档生成统计和图件")
    _add_figure_arguments(figures)
    comparison = commands.add_parser("compare-predictions", help="比较同一测试题上的两份预测")
    _add_comparison_arguments(comparison)
    args = parser.parse_args(argv)
    if args.command == "figures":
        _render_figures(args, figures)
    else:
        _compare_predictions(args, comparison)


def main(argv: list[str] | None = None) -> None:
    """兼容原有 omniglot-analysis 和 task5.cli 模块调用。
    Args:
        argv (list[str] | None): 命令行参数列表。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    _add_figure_arguments(parser)
    args = parser.parse_args(argv)
    _render_figures(args, parser)


def compare_predictions_main(argv: list[str] | None = None) -> None:
    """兼容原有逐题配对统计脚本。
    Args:
        argv (list[str] | None): 命令行参数列表。
    """
    parser = argparse.ArgumentParser(description="从两份正式测试归档输出逐题配对统计。")
    _add_comparison_arguments(parser)
    args = parser.parse_args(argv)
    _compare_predictions(args, parser)


def _compare_predictions(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """校验正式测试清单相同，再输出配对检验结果。
    Args:
        args (argparse.Namespace): 命令行参数。
        parser (argparse.ArgumentParser): 解析器对象。
    """
    from ..common.prediction_statistics import compare_runs

    try:
        result = compare_runs(args.baseline, args.candidate)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _render_figures(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """读取实验与原图目录，在指定输出目录中批量生成分析文件。
    Args:
        args (argparse.Namespace): 命令行参数。
        parser (argparse.ArgumentParser): 解析器对象。
    """
    import matplotlib

    # 服务器与终端共用离屏后端。绘图模块只在后端确定后载入。
    matplotlib.use("Agg")
    from . import overview, task1_task2, task3, task4_transformer
    from .archive import load_runs, write_inventory
    from .style import FONT, configure_style

    try:
        configure_style(args.font_path)
        runs = load_runs(args.runs_dir)
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        # 在同一文件系统上先完成全部图件。输入不完整时，已有报告仍可使用。
        with TemporaryDirectory(prefix=".task5-", dir=args.output_dir.parent) as folder:
            draft = Path(folder)
            summary = {
                "font": FONT,
                "inventory": write_inventory(runs, draft),
                "overview": overview.render(runs, args.data_dir, draft),
                "task1_task2": task1_task2.render(runs, draft),
                "task3": task3.render(runs, draft),
                "task4_transformer": task4_transformer.render(runs, args.data_dir, draft),
            }
            summary_path = draft / "analysis_summary.json"
            with summary_path.open("w", encoding="utf-8") as stream:
                json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for artifact in sorted(draft.iterdir()):
                artifact.replace(args.output_dir / artifact.name)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.error(str(error))

    count = summary["inventory"]["archive_count"]
    print(f"已核对 {count} 份运行归档，输出目录 {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
