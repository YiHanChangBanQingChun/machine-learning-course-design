"""统一入口。各任务仍由原有解析器校验参数和执行实验。"""

import argparse
from importlib import import_module
import sys


TASKS = {
    "task1": ("task1.cli", "main", "Koch 孪生网络复现"),
    "task2": ("task2.cli", "main", "对比损失孪生网络"),
    "task3": ("task3.cli", "main", "三胞胎网络与负样本挖掘"),
    "task4": ("task4.cli", "main", "CNN 分类及特征检索"),
    "task-t": ("task_t.cli", "main", "Transformer 骨干对照"),
    "task5": ("task5.cli", "task_main", "综合制图与逐题配对统计"),
    "experiment": ("experiment.cli", "main", "同字母表 20-way 1-shot 扩展"),
}


def main(argv: list[str] | None = None) -> None:
    """解析任务名，将剩余参数原样交给对应任务。
    
    Args:
        argv (list[str] | None): 命令行参数列表。
    """
    if argv is None:
        argv = sys.argv[1:]

    task_help = []
    for name, (_, _, description) in TASKS.items():
        task_help.append(f"  {name:<12} {description}")
    parser = argparse.ArgumentParser(
        prog="omniglot",
        description="Omniglot 课程实验",
        epilog="任务\n" + "\n".join(task_help),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("task", choices=TASKS, help="实验任务，可用 omniglot TASK --help 查看阶段")
    parser.add_argument("task_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    if not argv:
        parser.print_help()
        return

    arguments = parser.parse_args(argv)
    module_name, entry_point, _ = TASKS[arguments.task]
    module = import_module(f".{module_name}", package=__package__)
    run_task = getattr(module, entry_point)
    run_task(arguments.task_args, prog=f"{parser.prog} {arguments.task}")


def module_main() -> None:
    """保留旧版 python -m omniglot_learning 的任务 1 调用。
    仅在命令行参数中出现 task1 或 task1 的选项时才调用 task1.cli.main，否则调用统一入口 main。
    """
    argv = sys.argv[1:]
    if argv:
        first_argument = argv[0]
        legacy_action = first_argument in {"inspect", "train", "evaluate", "predict", "figures"}
        legacy_option = first_argument.startswith("-") and first_argument not in {"-h", "--help"}
        if legacy_action or legacy_option:
            from .task1.cli import main as task1_main

            task1_main(argv)
            return
    main(argv)
