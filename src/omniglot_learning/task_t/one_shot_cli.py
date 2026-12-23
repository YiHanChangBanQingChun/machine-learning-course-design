"""任务 4 方式 1 的 Transformer 骨干训练、评估和制图命令。"""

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
from .config import RECIPES, load_one_shot_transformer_config
from .one_shot import OneShotTransformerExperiment, render_figures


DEFAULT_CONFIG = Path("configs/task-t/one-shot_vit81_unshuffle_affine.toml")


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """提供方式 1 的检查、训练、测试与制图命令。

    Args:
        prog (str | None): 命令行程序名。

    Returns:
        argparse.ArgumentParser: 接收 ViT 配置、可选训练方案和执行参数的解析器。
    """
    parser = argparse.ArgumentParser(prog=prog, description="任务 4 方式 1：ViT 分类器与特征最近邻")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="方式 1 的 ViT 配置 TOML")
    parser.add_argument("--recipe", choices=RECIPES, help="可选平移、随机仿射或 AdamW 方案")
    parser.add_argument(
        "--feature-activation", choices=("relu", "identity"), help="覆盖最近邻特征是否经过分类头前的 ReLU",
    )
    add_execution_options(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="核对训练类别数、验证与测试查询数")
    train = commands.add_parser("train", help="训练分类器，按新字符 20-way 验证选权重")
    train.add_argument("--resume", action="store_true", help="从最近一个完整轮次继续训练")
    commands.add_parser("evaluate", help="用验证选出的权重评测 400 道 Lake 查询")
    commands.add_parser("figures", help="生成 ViT 结构图和训练曲线")
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """读取配置、定位运行目录并执行指定阶段。

    Args:
        argv (list[str] | None): 命令行参数。为 None 时读取当前进程参数。
        prog (str | None): 可选的程序名，用于测试和子命令帮助。
    """
    parser = build_parser(prog)
    arguments = parser.parse_args(argv)
    project_root = arguments.project_root.resolve()
    new_training = check_run_options(parser, arguments)

    try:
        config = load_one_shot_transformer_config(
            project_root / arguments.config, project_root, recipe=arguments.recipe,
        )
        config = replace(config, **execution_overrides(arguments))
        if arguments.feature_activation is not None:
            config = replace(config, feature_activation=arguments.feature_activation)
        run_directory = config.run_dir / config.protocol
        run_directory = resolve_run_directory(
            parser, arguments, project_root, run_directory, new_training,
        )
        if arguments.command == "figures":
            render_figures(run_directory, config.data_dir)
            print(f"figures={run_directory / 'figures'}")
            return

        config = replace(config, run_dir=run_directory)
        experiment = OneShotTransformerExperiment(config)
        if arguments.command == "inspect":
            result = experiment.inspect()
        else:
            print(f"run_dir={run_directory}", file=sys.stderr, flush=True)
            if arguments.command == "train":
                experiment.train(resume=arguments.resume)
                return
            result = experiment.evaluate()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
