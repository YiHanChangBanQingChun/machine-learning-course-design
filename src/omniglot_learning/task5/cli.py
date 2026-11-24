"""从已有 Omniglot 实验归档生成任务 5 统计和论文图。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib


def main(argv: list[str] | None = None) -> None:
    """读取实验与原图目录，在指定输出目录中批量生成分析文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="权重和实验日志目录")
    parser.add_argument("--data-dir", type=Path, default=Path("data/omniglot-py"), help="包含两份原始图片目录的数据根")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/report"), help="图件与统计文件输出目录")
    parser.add_argument("--font-path", type=Path, help="Times New Roman 字体文件，或包含该字体的目录")
    args = parser.parse_args(argv)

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
