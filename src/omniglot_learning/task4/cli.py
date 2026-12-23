"""任务 4 常规分类网络的数据核查、训练和评测命令。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from ..common.cli_options import (
    add_execution_options,
    check_run_options,
    execution_overrides,
    resolve_run_directory,
)
from ..common.runtime import select_device
from .config import PROTOCOLS, load_classification_config
from .experiment import ClassificationExperiment


PROFILE_CONFIGS = {
    "course": "configs/task4/course.toml",
    "paper81": "configs/task4/paper81.toml",
    "paper": "configs/task4/paper.toml",
}


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """定义输入尺寸、数据划分及实验各阶段的命令。

    Args:
        prog (str | None): 命令行程序名。

    Returns:
        argparse.ArgumentParser: 支持课程／论文配置、两种划分以及训练和评估阶段的解析器。
    """
    parser = argparse.ArgumentParser(prog=prog, description="Omniglot 任务 4：常规分类网络")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--profile", choices=PROFILE_CONFIGS, help="选择 28×28、81×81 或 105×105，默认 course")
    source.add_argument("--config", type=Path, help="自定义任务 4 TOML")
    parser.add_argument("--protocol", choices=PROTOCOLS, help="选择最近邻划分 one-shot 或类内划分 closed-set")
    add_execution_options(parser)
    parser.add_argument("--amp", action="store_true", help="使用 CUDA FP16 混合精度训练，运行前缀加 -amp")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="核查划分、图像数量和训练类别")
    train = commands.add_parser("train", help="训练分类网络并选择验证准确率最高的权重")
    train.add_argument("--resume", action="store_true", help="从最近一个完整轮次继续训练")
    commands.add_parser("evaluate", help="用验证选出的权重评测留出的测试集")
    commands.add_parser("compare-validation-readouts", help="方式 1 固定权重比较 ReLU 前后的验证最近邻")
    figures = commands.add_parser("figures", help="从已保存的运行记录导出 SVG 和 PNG")
    figures.add_argument("--architecture-only", type=Path, metavar="OUTPUT_DIR", help="按所选配置单独导出结构图到指定目录")
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """读取配置、定位运行目录并执行指定的阶段。

    Args:
        argv (list[str] | None): 命令行参数。为 None 时读取当前进程的参数。
    """
    parser = build_parser(prog)
    arguments = parser.parse_args(argv)
    new_training = check_run_options(parser, arguments)

    project_root = arguments.project_root.resolve()
    config_path = arguments.config
    if config_path is None:
        profile = arguments.profile or "course"
        config_path = Path(PROFILE_CONFIGS[profile])
    try:
        config = load_classification_config(project_root / config_path, project_root)
        config = replace(config, **execution_overrides(arguments))
        if arguments.protocol is not None:
            config = replace(config, protocol=arguments.protocol)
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

    run_name = config.protocol
    if config.amp:
        run_name = f"{run_name}-amp"
    run_directory = config.run_dir / run_name
    run_directory = resolve_run_directory(parser, arguments, project_root, run_directory, new_training)

    if arguments.command == "figures":
        from .figures import render_figures

        try:
            render_figures(run_directory, config.data_dir)
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"无法读取或绘制运行记录 {run_directory}：{error}")
        print(f"figures={run_directory / 'figures'}")
        return

    config = replace(config, run_dir=run_directory)
    experiment = ClassificationExperiment(config)
    if arguments.command == "inspect":
        result = experiment.inspect()
    else:
        print(f"run_dir={run_directory}", file=sys.stderr, flush=True)
        if arguments.command == "train":
            experiment.train(resume=arguments.resume)
            return
        if arguments.command == "compare-validation-readouts":
            result = experiment.compare_validation_readouts()
        else:
            result = experiment.evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
