"""课程任务共用的设备、种子和归档参数。"""

import argparse
from pathlib import Path

from .run_paths import create_run_directory, latest_run_directory


def _nonnegative_seed(value: str) -> int:
    """检查显式传入的随机种子，与配置文件使用相同的非负范围。
    Args:
        value (str): 命令行传入的种子文本。
    Returns:
        int: 解析后的非负整数种子。
    """
    try:
        seed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("随机种子需要是非负整数") from error
    if seed < 0:
        raise argparse.ArgumentTypeError("随机种子需要是非负整数")
    return seed


def add_execution_options(parser: argparse.ArgumentParser) -> None:
    """在各任务的阶段命令之前注册通用参数。
    Args:
        parser (argparse.ArgumentParser): 待扩展的任务命令行解析器。
    """
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="配置和数据相对路径的项目根目录")
    parser.add_argument("--seed", type=_nonnegative_seed, help="覆盖配置中的随机种子")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), help="覆盖配置中的设备")
    run_paths = parser.add_mutually_exclusive_group()
    run_paths.add_argument("--run-dir", type=Path, help="指定已有归档，省略时使用同一配置的最新运行")
    run_paths.add_argument("--run-prefix", type=Path, help="为新训练指定时间戳目录的前缀")


def execution_overrides(arguments: argparse.Namespace) -> dict[str, int | str]:
    """收集显式指定的设备或随机种子，缺省参数沿用配置。
    Args:
        arguments (argparse.Namespace): 已解析的命令行参数。
    Returns:
        dict[str, int | str]: 需要覆盖配置文件默认值的字段。
    """
    overrides = {}
    if arguments.seed is not None:
        overrides["seed"] = arguments.seed
    if arguments.device is not None:
        overrides["device"] = arguments.device
    return overrides


def check_run_options(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> bool:
    """校验阶段与归档参数的组合，返回是否需要创建新训练目录。
    Args:
        parser (argparse.ArgumentParser): 参数出错时使用的解析器。
        arguments (argparse.Namespace): 已解析的命令行参数。
    Returns:
        bool: 当前命令是否为全新的训练启动。
    """
    new_training = arguments.command == "train" and not arguments.resume
    if new_training and arguments.run_dir is not None:
        parser.error("新训练会创建带时间戳的目录。续训时使用 --run-dir 和 train --resume")
    if arguments.run_prefix is not None and not new_training:
        parser.error("--run-prefix 仅用于新训练。已有归档请使用 --run-dir")
    return new_training


def resolve_run_directory(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
    project_root: Path,
    base_directory: Path,
    new_training: bool,
    *,
    require_existing: bool = True,
) -> Path:
    """为新训练创建目录，或为读取阶段定位明确指定的归档。
    Args:
        parser (argparse.ArgumentParser): 参数出错时使用的解析器。
        arguments (argparse.Namespace): 已解析的命令行参数。
        project_root (Path): 相对路径对应的项目根目录。
        base_directory (Path): 当前任务的默认归档根目录。
        new_training (bool): 是否创建新的训练目录。
        require_existing (bool): 指定归档时是否要求目录已存在。
    Returns:
        Path: 本次命令使用的运行目录。
    """
    run_directory = base_directory
    if arguments.run_dir is not None:
        run_directory = (project_root / arguments.run_dir).resolve()
        if require_existing and not run_directory.is_dir():
            parser.error(f"找不到指定的运行目录：{run_directory}")
    elif new_training:
        if arguments.run_prefix is not None:
            run_directory = (project_root / arguments.run_prefix).resolve()
        run_directory = create_run_directory(run_directory)
    elif arguments.command != "inspect":
        run_directory = latest_run_directory(run_directory)
    return run_directory
