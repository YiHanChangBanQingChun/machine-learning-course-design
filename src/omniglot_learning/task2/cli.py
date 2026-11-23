"""任务 2 的数据核查、对比训练与最近邻评估命令。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from ..common.run_paths import create_run_directory, latest_run_directory
from ..common.runtime import select_device
from .config import load_contrastive_config, validate_margin
from .experiment import ContrastiveExperiment

PROFILE_CONFIGS = {"course": "configs/task2/course.toml", "paper": "configs/task2/paper.toml"}


def build_parser() -> argparse.ArgumentParser:
    """定义任务 2 的运行配置和核查、训练、评估及制图命令。

    Returns:
        argparse.ArgumentParser: 可解析任务 2 配置、运行目录及阶段命令的解析器。
    """
    parser = argparse.ArgumentParser(description="Omniglot 任务 2：对比损失和最近邻识别")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--profile", choices=PROFILE_CONFIGS, help="课程 28×28 或原尺寸 105×105，默认 course")
    source.add_argument("--config", type=Path, help="自定义任务 2 TOML")
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="数据和运行目录的相对路径基准")
    parser.add_argument("--run-dir", type=Path, help="指定已有实验目录，省略时选择同一配置的最新运行")
    parser.add_argument("--margin", type=float, help="覆盖配置中的对比损失间隔 m，范围为 (0, 2)")
    parser.add_argument(
        "--train-cross-drawer-negatives", action="store_true",
        help="只在训练时要求负对跨书写编号，使用独立的 -cross-drawer 运行目录",
    )
    parser.add_argument("--amp", action="store_true", help="CUDA FP16 混合精度训练，使用独立的 -amp 运行目录")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="检查数据划分和实验参数")
    train = commands.add_parser("train", help="训练模型，并在固定验证轮次上选择权重与距离")
    train.add_argument("--resume", action="store_true", help="从最近一个完整轮次继续训练")
    commands.add_parser("evaluate", help="用验证集选出的模型和距离执行固定的 400 次测试")
    figures = commands.add_parser("figures", help="从已保存的运行记录导出 SVG 和 PNG")
    figure_source = figures.add_mutually_exclusive_group()
    figure_source.add_argument("--margin-run", type=Path, action="append", default=[], help="加入另一间隔的运行目录，可多次指定")
    figure_source.add_argument("--architecture-only", type=Path, metavar="OUTPUT_DIR", help="按所选配置单独导出结构图到指定目录")
    return parser


def main(argv: list[str] | None = None) -> None:
    """解析参数，匹配实验目录，执行所选命令。

    Args:
        argv (list[str] | None): 命令行参数，省略时读取当前进程的参数。
    """
    parser = build_parser()
    arguments = parser.parse_args(argv)
    new_training = arguments.command == "train" and not arguments.resume
    if new_training and arguments.run_dir is not None:
        parser.error("新训练自动创建运行目录，指定已有运行续训时请使用 train --resume")
    project_root = arguments.project_root.resolve()
    config_path = arguments.config
    if config_path is None:
        profile = arguments.profile or "course"
        config_path = Path(PROFILE_CONFIGS[profile])
    try:
        config = load_contrastive_config(project_root / config_path, project_root)
        if arguments.margin is not None:
            validate_margin(arguments.margin)
            config = replace(config, margin=arguments.margin)
        if arguments.train_cross_drawer_negatives:
            config = replace(config, train_cross_drawer_negatives=True)
        if arguments.amp:
            config = replace(config, amp=True)
        if config.amp and arguments.command == "train" and select_device(config.device).type != "cuda":
            parser.error("AMP 训练需要可用的 CUDA 设备")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    if arguments.command == "figures" and arguments.architecture_only is not None:
        from .figures import plot_architecture

        output_dir = (project_root / arguments.architecture_only).resolve()
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            plot_architecture(output_dir, config.architecture, config.embedding_dim)
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
        print(f"figures={output_dir}")
        return

    run_directory = config.run_dir
    if arguments.margin is not None:
        run_directory = run_directory.with_name(f"{run_directory.name}-margin-{config.margin!r}")
    if config.train_cross_drawer_negatives:
        run_directory = run_directory.with_name(f"{run_directory.name}-cross-drawer")
    if config.amp:
        run_directory = run_directory.with_name(f"{run_directory.name}-amp")
    if arguments.run_dir is not None:
        run_directory = (project_root / arguments.run_dir).resolve()
        if not run_directory.is_dir():
            parser.error(f"找不到指定的运行目录：{run_directory}")
    elif new_training:
        run_directory = create_run_directory(run_directory)
    elif arguments.command != "inspect":
        run_directory = latest_run_directory(run_directory)

    if arguments.command == "figures":
        from .figures import render_figures

        try:
            margin_runs = []
            for path in arguments.margin_run:
                margin_runs.append((project_root / path).resolve())
            render_figures(run_directory, margin_runs)
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"无法读取或绘制运行记录 {run_directory}：{error}")
        print(f"figures={run_directory / 'figures'}")
        return

    config = replace(config, run_dir=run_directory)
    experiment = ContrastiveExperiment(config)
    if arguments.command == "inspect":
        result = experiment.inspect()
    else:
        print(f"run_dir={run_directory}", file=sys.stderr, flush=True)
        if arguments.command == "train":
            experiment.train(resume=arguments.resume)
            return
        result = experiment.evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
