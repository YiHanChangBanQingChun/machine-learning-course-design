"""运行任务 4 方式 2 的 CNN／ViT 对照及归档比较。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from ..common.run_paths import create_run_directory, latest_run_directory
from .comparison import VALIDATION_CHANGES, compare_runs, compare_validation
from .config import RECIPES, load_backbone_comparison_config
from .experiment import BackboneComparisonExperiment
from .model import VIT_ARCHITECTURES


DEFAULT_CONFIG = Path("configs/task-cnn/transformer.toml")
DEFAULT_CNN_RUN = Path("runs/task4/course-wd-5e-4/closed-set_20261121-133337")
DEFAULT_VIT_RUN = Path("runs/task-cnn/transformer/closed-set_20261121-172323")


def build_parser() -> argparse.ArgumentParser:
    """分别提供训练、测试、制图和只读结果比较的命令。

    Returns:
        argparse.ArgumentParser: 支持闭集对照配置、训练、评估和归档比较的解析器。
    """
    parser = argparse.ArgumentParser(description="任务 4 方式 2 的 CNN 与 ViT 对照")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="课程版对照 TOML，默认使用 ViT")
    parser.add_argument("--recipe", choices=RECIPES, help="对所选 ViT 应用平移增强或 AdamW 方案")
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="配置和数据路径的项目根目录")
    parser.add_argument("--run-dir", type=Path, help="用于续训、验证对照、测试或制图的已有运行目录")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="核查输入尺寸、闭集划分和类别数")
    train = commands.add_parser("train", help="训练分类器，按闭集验证准确率选权重")
    training_source = train.add_mutually_exclusive_group()
    training_source.add_argument("--resume", action="store_true", help="在同一运行目录继续训练")
    training_source.add_argument(
        "--extend-from", type=Path, help="从达到轮次上限的 SGD 归档续训到新的运行目录",
    )
    commands.add_parser("evaluate", help="评估最优权重，保存准确率、交叉熵和逐样本预测")
    commands.add_parser("figures", help="生成结构图、训练曲线和闭集混淆图")
    validation = commands.add_parser("compare-validation", help="按最佳验证轮次对照两组 ViT")
    validation.add_argument("--baseline-run", type=Path, default=DEFAULT_VIT_RUN, help="基线归档，默认使用原始 vit28")
    validation.add_argument(
        "--change", choices=VALIDATION_CHANGES, default="architecture",
        help="允许变化的条件，默认比较架构。比较训练方案时使用相同的架构",
    )
    compare = commands.add_parser("compare", help="比较已有 CNN 和 ViT 的测试结果与训练成本")
    compare.add_argument("--cnn-run", type=Path, default=DEFAULT_CNN_RUN, help="已有 CNN 归档，默认使用任务 4 优选组")
    compare.add_argument("--transformer-run", type=Path, help="已有 ViT 归档，默认使用所选 ViT 配置的最新运行")
    return parser


def _run_comparison(arguments: argparse.Namespace, project_root: Path) -> dict:
    """定位已有的两个归档，比较时无需加载图像或检查点。

    Args:
        arguments (argparse.Namespace): 含 CNN 和 ViT 运行路径或可用于查找最新运行的配置。
        project_root (Path): 相对配置和运行目录的解析基准。

    Returns:
        dict: 含准确率、交叉熵、耗时及逐图判定变化的对照结果。

    Raises:
        ValueError: 未指定 ViT 归档且所选配置并非 ViT，或归档之间的对照条件不一致。
    """
    cnn_run = (project_root / arguments.cnn_run).resolve()
    if arguments.transformer_run is None:
        config_path = project_root / arguments.config
        config = load_backbone_comparison_config(config_path, project_root, recipe=arguments.recipe)
        if config.architecture not in VIT_ARCHITECTURES:
            raise ValueError("请使用 ViT 配置，或用 --transformer-run 指定 ViT 归档")
        transformer_run = latest_run_directory(config.run_dir / config.protocol)
    else:
        transformer_run = (project_root / arguments.transformer_run).resolve()
    result = compare_runs(cnn_run, transformer_run)
    return result


def _run_validation_comparison(arguments: argparse.Namespace, project_root: Path) -> dict:
    """确定验证候选与基线归档，再从保存的元数据核对实验条件。

    Args:
        arguments (argparse.Namespace): 候选路径或用于查找候选的配置，以及基线与改动类型。
        project_root (Path): 相对配置和运行路径的解析基准。

    Returns:
        dict: 两份验证摘要及候选相对基线的准确率变化。
    """
    baseline_run = (project_root / arguments.baseline_run).resolve()
    if arguments.run_dir is not None:
        candidate_run = (project_root / arguments.run_dir).resolve()
    else:
        config_path = project_root / arguments.config
        config = load_backbone_comparison_config(config_path, project_root, recipe=arguments.recipe)
        candidate_run = latest_run_directory(config.run_dir / config.protocol)
    result = compare_validation(baseline_run, candidate_run, change=arguments.change)
    return result


def main(argv: list[str] | None = None) -> None:
    """从项目根目录定位实验，调用任务 4 的训练和测试流程。

    Args:
        argv (list[str] | None): 命令行参数。为 None 时读取当前进程的参数。
    """
    parser = build_parser()
    arguments = parser.parse_args(argv)
    project_root = arguments.project_root.resolve()
    if arguments.command == "compare" and arguments.run_dir is not None:
        parser.error("compare 请用 --cnn-run 和 --transformer-run 定位归档")
    new_training = arguments.command == "train" and not arguments.resume
    if new_training and arguments.run_dir is not None:
        parser.error("新训练自动创建运行目录，续训可用 --run-dir 和 train --resume")

    try:
        if arguments.command == "compare":
            result = _run_comparison(arguments, project_root)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return
        if arguments.command == "compare-validation":
            result = _run_validation_comparison(arguments, project_root)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return

        config_path = project_root / arguments.config
        config = load_backbone_comparison_config(config_path, project_root, recipe=arguments.recipe)
        run_dir = config.run_dir / config.protocol
        if arguments.run_dir is not None:
            run_dir = (project_root / arguments.run_dir).resolve()
        elif new_training:
            run_dir = create_run_directory(run_dir)
        elif arguments.command != "inspect":
            run_dir = latest_run_directory(run_dir)

        if arguments.command == "figures":
            from .figures import render_figures

            render_figures(run_dir, config.data_dir)
            print(f"figures={run_dir / 'figures'}")
            return

        config = replace(config, run_dir=run_dir)
        experiment = BackboneComparisonExperiment(config)
        if arguments.command == "inspect":
            result = experiment.inspect()
        else:
            print(f"run_dir={run_dir}", file=sys.stderr, flush=True)
            if arguments.command == "train":
                if arguments.extend_from is None:
                    experiment.train(resume=arguments.resume)
                else:
                    source_run = (project_root / arguments.extend_from).resolve()
                    experiment.extend_training(source_run)
                return
            result = experiment.evaluate()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
