"""训练、评估并绘制同字母表 20-way 1-shot 扩展实验。"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from statistics import median
import time

import torch
from torch.nn import functional as F

from omniglot_learning.common.data import WAYS, build_episodes
from omniglot_learning.common.runtime import describe_data, select_device, write_history, write_json
from omniglot_learning.experiment.data import IMAGE_SIZE, TrainEpisodes, load_experiment_data
from omniglot_learning.experiment.evaluation import EpisodeEvaluator
from omniglot_learning.experiment.model import SpatialEncoder
from omniglot_learning.experiment.training import EPISODE_LOGIT_SCALE, train_epoch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VALIDATION_SEED = 1729
PAPER_ACCURACY = 0.92


def read_json(path: Path) -> dict:
    """读取已归档的配置、数据指纹或结果。
    Args:
        path (Path): JSON 归档路径。
    Returns:
        dict: 解析后的字典。
    """
    document = path.read_text(encoding="utf-8")
    values = json.loads(document)
    return values


def save_checkpoint(path: Path, payload: dict) -> None:
    """以同目录临时文件保存完整检查点，避免读取半写入的权重。
    Args:
        path (Path): 最终检查点路径。
        payload (dict): 需要保存的状态字典。
    """
    temporary_path = path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def train(args: argparse.Namespace) -> None:
    """训练新模型或从末轮恢复，并按固定验证任务保存最佳权重。
    Args:
        args (argparse.Namespace): 已解析的训练命令参数。
    """
    run = args.run.resolve()
    if args.resume:
        config = read_json(run / "config.json")
        if (run / "metrics.json").exists():
            raise RuntimeError("This run has a formal test result. Start a separate run for further training.")
    else:
        config = vars(args).copy()
        for name in ("command", "run", "resume"):
            del config[name]
        data_dir = args.data
        if data_dir is None:
            data_dir = PROJECT_ROOT / "data"
        config["data"] = str(data_dir.resolve())
        config["validation_seed"] = VALIDATION_SEED
        if (run / "config.json").exists():
            raise FileExistsError(f"Run already exists: {run}")
    device = select_device(config["device"])
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    data_dir = Path(config["data"])
    if args.resume and args.data is not None:
        data_dir = args.data.resolve()
        config["data"] = str(data_dir)
    image_size = config.get("image_size", IMAGE_SIZE)
    corpus, train_split, validation_split, test_split = load_experiment_data(data_dir, image_size)
    split = describe_data(corpus, (train_split, validation_split, test_split))
    sampler = TrainEpisodes(train_split, config["queries"])
    orientation_count = 1
    if config["quarter_turns"]:
        orientation_count = 4
    config["classes"] = sampler.class_count * orientation_count
    model = SpatialEncoder(
        config["classes"], config["width"], config.get("local_weight", 0.0),
        image_size, config.get("learned_relation", False),
    ).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    # 所有训练种子与配方复用同一验证题库，保证选模指标可比。
    validation_episodes = build_episodes(validation_split, config["validation_rounds"], config["validation_seed"])
    evaluator = EpisodeEvaluator(validation_episodes)
    images = corpus.images.to(device)
    history = []
    best_epoch = 0
    best_key = (-1, -math.inf)
    stop_reason = "epoch_limit"
    checkpoint_path = run / "last.pt"
    split_path = run / "split.json"
    if args.resume and split_path.is_file():
        if split != read_json(split_path):
            raise ValueError("The data fingerprint differs from the original run")
    if args.resume and checkpoint_path.is_file():
        if not split_path.is_file():
            raise FileNotFoundError(split_path)
        state = torch.load(checkpoint_path, weights_only=True, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_epoch = state["best_epoch"]
        best_key = tuple(state["best_key"])
        if args.data is not None:
            write_json(run / "config.json", config)
    else:
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / "config.json", config)
        write_json(run / "split.json", split)
        encoder_parameters = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if not name.startswith("classifier.")
        )
        trainable_parameters = sum(parameter.numel() for parameter in model.parameters())
        environment = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "precision": "float32",
            "encoder_parameters": encoder_parameters,
            "trainable_parameters": trainable_parameters,
        }
        write_json(run / "environment.json", environment)
    print(f"run_dir={run}", flush=True)
    print(f"{device} | {len(evaluator.indices)} 张不同的验证图像", flush=True)
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        # 首轮使用初始学习率，最后一轮衰减到初值的 10%。
        decay_epochs = max(1, config["epochs"] - 1)
        progress = (epoch - 1) / decay_epochs
        cosine_factor = (1 + math.cos(math.pi * progress)) / 2
        learning_rate = config["lr"] * (0.1 + 0.9 * cosine_factor)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        loss, train_accuracy = train_epoch(model, images, sampler, optimizer, config, epoch)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        scores = evaluator.scores(model, images)
        validation = evaluator.summary(scores)
        # 验证始终使用单视图，以查询级交叉熵作为准确率并列时的选模条件。
        validation_logits = EPISODE_LOGIT_SCALE * scores.flatten(0, 1)
        validation_targets = evaluator.targets.flatten()
        validation_loss = float(F.cross_entropy(validation_logits, validation_targets))
        seconds = time.perf_counter() - start
        row = {
            "epoch": epoch,
            "loss": loss,
            "train_accuracy": train_accuracy,
            "lr": learning_rate,
            "validation_correct": validation["correct"],
            "validation_accuracy": validation["accuracy"],
            "validation_loss": validation_loss,
            "seconds": seconds,
        }
        history.append(row)
        # 同正确数时优先采用交叉熵更低的检查点。
        key = (validation["correct"], -validation_loss)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            save_checkpoint(run / "best.pt", {"model": model.state_dict(), "epoch": epoch})
            validation["epoch"] = epoch
            validation["selection_loss"] = validation_loss
            write_json(run / "validation.json", validation)
        last_state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_epoch": best_epoch,
            "best_key": best_key,
        }
        save_checkpoint(run / "last.pt", last_state)
        write_history(run / "history.csv", history)
        print(f"epoch {epoch:02d} | train {train_accuracy:.2%} | val {validation['accuracy']:.2%} | "
              f"loss {loss:.4f} | {seconds:.1f}s | best {best_epoch}", flush=True)
        if seconds > config["epoch_budget"]:
            stop_reason = "epoch_budget"
            print(f"Epoch exceeded the {config['epoch_budget']}s budget. Ending this run.", flush=True)
            break
        if epoch - best_epoch >= config["patience"]:
            stop_reason = "early_stopping"
            break
    timings = [row["seconds"] for row in history]
    images_per_class = config["queries"] + 1
    episodes_per_epoch = config["steps"] * config["episode_batch"]
    images_per_epoch = episodes_per_epoch * WAYS * images_per_class
    training_summary = {
        "epochs": len(history),
        "best_epoch": best_epoch,
        "epoch_seconds_median": median(timings),
        "epoch_seconds_max": max(timings),
        "total_epoch_seconds": sum(timings),
        "images_per_epoch": images_per_epoch,
        "steps_per_epoch": config["steps"],
        "epoch_budget_seconds": config["epoch_budget"],
        "within_epoch_budget": max(timings) <= config["epoch_budget"],
        "stop_reason": stop_reason,
    }
    write_json(run / "training.json", training_summary)


def evaluate(args: argparse.Namespace) -> None:
    """在指定划分用已选权重评估，或复核正式测试的逐题预测。
    Args:
        args (argparse.Namespace): 已解析的评估命令参数。
    """
    run = args.run.resolve()
    config = read_json(run / "config.json")
    formal_result = run / "metrics.json"
    diagnostic_dir = None
    if args.diagnostic_dir is not None:
        diagnostic_dir = args.diagnostic_dir.resolve()
        if args.split != "test" or not formal_result.is_file() or not (run / "predictions.json").is_file():
            raise ValueError("诊断要求已有锁定视图的正式测试")
        if diagnostic_dir == run or (diagnostic_dir / "config.json").exists():
            raise ValueError("诊断结果需要单独的目录")
    device = select_device(args.device)
    torch.set_num_threads(4)
    data_dir = Path(config["data"])
    if args.data is not None:
        data_dir = args.data.resolve()
    image_size = config.get("image_size", IMAGE_SIZE)
    corpus, train_split, validation_split, test_split = load_experiment_data(data_dir, image_size)
    split = describe_data(corpus, (train_split, validation_split, test_split))
    if split != read_json(run / "split.json"):
        raise ValueError("The data fingerprint differs from the original run")
    checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    model = SpatialEncoder(
        config["classes"], config["width"], config.get("local_weight", 0.0),
        image_size, config.get("learned_relation", False),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device, memory_format=torch.channels_last)
    images = corpus.images.to(device)
    if args.split == "validation":
        episodes = build_episodes(validation_split, config["validation_rounds"], config["validation_seed"])
    else:
        if not (run / "training.json").exists():
            raise RuntimeError("Finish training before the formal test")
        episodes = build_episodes(test_split, 20, 0)
    evaluator = EpisodeEvaluator(episodes)
    scores = evaluator.scores(model, images, args.views)
    summary = evaluator.summary(scores)
    summary["epoch"] = checkpoint["epoch"]
    summary["views"] = args.views
    summary["device"] = str(device)
    if args.split == "test":
        if diagnostic_dir is None and formal_result.exists():
            if read_json(formal_result)["views"] != args.views or not (run / "predictions.json").exists():
                raise RuntimeError("A different formal test is already recorded in this run")
            archived = read_json(run / "predictions.json")["trials"]
            replayed = evaluator.predictions(corpus, scores)["trials"]
            keys = ("run", "query_path", "support_paths", "target_index", "predicted_index")
            # 连同查询和候选次序一起核对，避免仅凭汇总准确率判断复现。
            for old_trial, new_trial in zip(archived, replayed, strict=True):
                for key in keys:
                    if old_trial[key] != new_trial[key]:
                        raise ValueError(f"Replay differs from the archived test: {old_trial['query_path']} ({key})")
            print("All archived Lake trial predictions reproduced.")
        else:
            output_dir = run
            if diagnostic_dir is not None:
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                output_dir = diagnostic_dir
                summary["diagnostic"] = True
            summary["trial_count"] = summary["queries"]
            summary["one_shot_accuracy"] = summary["accuracy"]
            summary["koch_2015_reported_accuracy"] = PAPER_ACCURACY
            summary["difference_percentage_points"] = 100 * (summary["accuracy"] - PAPER_ACCURACY)
            predictions = evaluator.predictions(corpus, scores)
            write_json(output_dir / "predictions.json", predictions)
            write_json(output_dir / "metrics.json", summary)
    else:
        write_json(run / f"validation-{args.views}.json", summary)
    accuracy_line = (
        f"{args.split} | {args.views} | {summary['correct']}/{summary['queries']} | {summary['accuracy']:.2%}"
    )
    print(accuracy_line, flush=True)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """定义训练、锁定视图评估与归档制图三个阶段的参数。
    Args:
        prog (str | None): 命令行程序名。
    Returns:
        argparse.ArgumentParser: 包含三个子命令的解析器。
    """
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="训练共享编码器并用固定验证题选模")
    training.add_argument("--run-dir", "--run", dest="run", type=Path, required=True, help="新训练或续训的归档路径")
    training.add_argument("--data-dir", "--data", dest="data", type=Path, help="训练数据根目录")
    training.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--epochs", type=int, default=24)
    training.add_argument("--steps", type=int, default=85)
    training.add_argument("--patience", type=int, default=8)
    training.add_argument("--episode-batch", type=int, default=2)
    training.add_argument("--queries", type=int, default=3)
    training.add_argument("--image-size", choices=(40, 56), type=int, default=IMAGE_SIZE)
    training.add_argument("--width", type=int, default=32)
    training.add_argument("--validation-rounds", type=int, default=120)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--weight-decay", type=float, default=0.0005)
    training.add_argument("--aux-weight", type=float, default=0.35)
    training.add_argument("--local-weight", type=float, default=0.0)
    training.add_argument("--learned-relation", action="store_true")
    training.add_argument("--elastic", type=float, default=0.0)
    training.add_argument("--affine", type=float, default=1.0)
    training.add_argument("--quarter-turns", action="store_true")
    training.add_argument("--epoch-budget", type=float, default=300)
    training.add_argument("--resume", action="store_true")
    evaluation = commands.add_parser("evaluate", help="评估指定视图或逐题复核正式测试")
    evaluation.add_argument("--run-dir", "--run", dest="run", type=Path, required=True, help="已有运行的归档路径")
    evaluation.add_argument("--data-dir", "--data", dest="data", type=Path, help="评估时原始数据的新位置")
    evaluation.add_argument("--split", choices=("validation", "test"), required=True)
    evaluation.add_argument("--views", choices=("single", "three", "quarter", "quarter-three"), default="single")
    evaluation.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="cpu")
    evaluation.add_argument("--diagnostic-dir", type=Path, help="正式测试锁定后，另存其它视图的诊断结果")
    figures = commands.add_parser("figures", help="从训练及评估归档导出 SVG 和 300 dpi PNG")
    figures.add_argument("--run-dir", "--run", dest="run", type=Path, required=True, help="已有运行的归档路径")
    figures.add_argument("--data-dir", "--data", dest="data", type=Path, help="绘制测试错例时原始数据的新位置")
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """核查参数，再执行训练或评估。
    Args:
        argv (list[str] | None): 命令行参数；省略时读取 sys.argv。
        prog (str | None): 命令行程序名。
    """
    parser = build_parser(prog)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            training_counts = (
                args.epochs, args.steps, args.patience, args.episode_batch, args.width, args.validation_rounds,
            )
            if not 1 <= args.queries <= 11 or min(training_counts) < 1:
                raise ValueError("训练计数必须为正整数，每类查询图数必须在 1 到 11 之间")
            positive_values = (args.epoch_budget, args.lr)
            if any(not math.isfinite(value) or value <= 0 for value in positive_values):
                raise ValueError("学习率和单轮时间预算必须为有限正数")
            nonnegative_values = (args.weight_decay, args.aux_weight, args.affine, args.elastic)
            if any(not math.isfinite(value) or value < 0 for value in nonnegative_values):
                raise ValueError("权重衰减、辅助损失权重和增强幅度必须为有限非负数")
            if not 0 <= args.local_weight <= 1:
                raise ValueError("局部匹配权重必须在 0 到 1 之间")
            if args.learned_relation and not args.local_weight:
                raise ValueError("关系头需要正的局部匹配权重")
            train(args)
        elif args.command == "evaluate":
            evaluate(args)
        else:
            from .figures import render_figures

            output_dir = render_figures(args.run.resolve(), args.data)
            print(f"figures={output_dir}", flush=True)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
