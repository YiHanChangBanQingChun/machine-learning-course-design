"""解析任务 1 的终端参数并分发到对应的实验阶段。"""

import argparse
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
import sys

from ..common.backbone import PAPER_STAGE_SIZES
from ..common.cli_options import (
    add_execution_options,
    check_run_options,
    execution_overrides,
    resolve_run_directory,
)
from ..common.runtime import select_device
from .config import PAPER_VARIANTS, LayerConfig, load_config, select_paper_variant
from .experiment import Experiment

PROFILE_CONFIGS = {
    "course": "configs/task1/course.toml",
    "course32": "configs/task1/course32.toml",
    "paper81": "configs/task1/paper81.toml",
    "paper": "configs/task1/paper.toml",
}


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """定义实验模式、运行目录及各阶段的终端参数。

    Args:
        prog (str | None): 命令行程序名。

    Returns:
        argparse.ArgumentParser: 包含数据核查、训练、评估、预测和制图子命令的解析器。
    """
    parser = argparse.ArgumentParser(prog=prog, description="Koch 2015 Omniglot 单样本学习复现")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--profile", choices=PROFILE_CONFIGS, help="课程 28×28、尺寸对照 32×32 或 81×81、论文 105×105")
    source.add_argument("--config", type=Path, help="自定义 TOML 或以前的实验配置")
    parser.add_argument("--variant", choices=PAPER_VARIANTS, help="为课程版或论文版选择论文表 1 的配对与增强组合")
    parser.add_argument("--amp", action="store_true", help="CUDA FP16 混合精度训练，使用独立的 -amp 运行目录")
    parser.add_argument("--score-l2", type=float, help="论文版评分层的 L2 系数 λ，范围为 [0, 0.1]")
    parser.add_argument("--legacy-sgd", action="store_true", help="复跑早期论文尺寸归档所用的 SGD 动量")
    parser.add_argument("--legacy-protocol", action="store_true", help="使用旧归档的配对、验证抽样与优化规则")
    parser.add_argument("--batched-pairs", action="store_true", help="在训练设备上批量构造图像对与仿射副本")
    parser.add_argument(
        "--independent-train-pairs", action="store_true", help="仅将训练正负对切换为独立抽样，用于受控对照",
    )
    add_execution_options(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="检查图像划分和固定任务")
    train = commands.add_parser("train", help="使用训练和验证集拟合模型")
    train.add_argument("--resume", action="store_true", help="从最近一轮检查点继续训练")
    commands.add_parser("evaluate", help="用最优验证模型执行测试")
    prediction = commands.add_parser("predict", help="为一张原始图像在 20 个候选中找最相似的字符")
    prediction.add_argument("--query", required=True, type=Path, help="原始 105×105 查询图像")
    prediction.add_argument("--support", required=True, nargs=20, type=Path, help="20 个类别各提供一张原始图像")
    commands.add_parser("figures", help="将已保存的运行结果导出为 SVG 和 PNG")
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """加载配置、确定运行目录并执行所选实验阶段。

    Args:
        argv (list[str] | None): 命令行参数列表，省略时使用当前进程的参数。

    Raises:
        SystemExit: 请求帮助，或参数、运行目录未通过命令行校验。
    """
    parser = build_parser(prog)
    arguments = parser.parse_args(argv)
    if arguments.variant is not None and arguments.config is not None:
        parser.error("--variant 用于 course 或 paper 预设。使用 --config 时，请在 TOML 内设置配对参数")

    new_training = check_run_options(parser, arguments)

    project_root = arguments.project_root.resolve()
    config_path = arguments.config
    if config_path is None:
        profile = arguments.profile
        if profile is None:
            profile = "course"
        config_path = Path(PROFILE_CONFIGS[profile])
    config_path = project_root / config_path
    config = load_config(config_path, project_root)
    config = replace(config, **execution_overrides(arguments))
    if arguments.variant is not None:
        config = select_paper_variant(config, arguments.variant)
    run_directory = config.run_dir
    if arguments.legacy_protocol:
        config = replace(config, legacy_protocol=True)
        run_directory = run_directory.with_name(f"{run_directory.name}-legacy-protocol")
    if arguments.batched_pairs:
        config = replace(config, batched_pairs=True)
    if config.batched_pairs:
        run_directory = run_directory.with_name(f"{run_directory.name}-batched-pairs")
    if arguments.independent_train_pairs:
        config = replace(config, independent_train_pairs=True)
    if config.independent_train_pairs:
        if config.legacy_protocol:
            parser.error("旧协议已经使用独立训练配对。受控对照使用 --independent-train-pairs")
        run_directory = run_directory.with_name(f"{run_directory.name}-independent-pairs")
    if arguments.legacy_sgd:
        if config.architecture != "paper105":
            parser.error("--legacy-sgd 适用于 paper105")
        config = replace(config, legacy_sgd=True)
    if config.legacy_sgd:
        run_directory = run_directory.with_name(f"{run_directory.name}-legacy-sgd")
    if arguments.score_l2 is not None:
        if config.architecture not in PAPER_STAGE_SIZES:
            parser.error("--score-l2 适用于 paper81 或 paper105")
        penalty = arguments.score_l2
        if not isfinite(penalty) or not 0 <= penalty <= 0.1:
            parser.error("--score-l2 需要是 [0, 0.1] 内的有限数值")
        layers = config.layers.copy()
        score_layer = layers.get("similarity_layer", LayerConfig())
        layers["similarity_layer"] = replace(score_layer, l2_penalty=penalty)
        config = replace(config, layers=layers)
        run_directory = run_directory.with_name(f"{run_directory.name}-score-l2-{penalty!r}")
    if arguments.amp:
        config = replace(config, amp=True)
    if config.amp and arguments.command == "train" and select_device(config.device).type != "cuda":
        parser.error("AMP 训练需要可用的 CUDA 设备")

    if config.amp:
        run_directory = run_directory.with_name(f"{run_directory.name}-amp")
    run_directory = resolve_run_directory(parser, arguments, project_root, run_directory, new_training)

    config = replace(config, run_dir=run_directory)
    experiment = Experiment(config)
    if arguments.command != "inspect":
        print(f"run_dir={run_directory}", file=sys.stderr, flush=True)
    if arguments.command == "inspect":
        result = experiment.inspect()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif arguments.command == "train":
        experiment.train(resume=arguments.resume)
    elif arguments.command == "evaluate":
        result = experiment.evaluate()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif arguments.command == "predict":
        query_path = arguments.query.resolve()
        support_paths = []
        for path in arguments.support:
            support_paths.append(path.resolve())
        result = experiment.predict(query_path, support_paths)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif arguments.command == "figures":
        experiment.figures()


if __name__ == "__main__":
    main()
