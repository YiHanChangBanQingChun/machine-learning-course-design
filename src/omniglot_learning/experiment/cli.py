"""Train and evaluate the independent 20-way 1-shot Omniglot experiment."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np
import torch
from torch.nn import functional as F

from omniglot_learning.common.data import WAYS, build_episodes
from omniglot_learning.common.runtime import describe_data, select_device, write_history, write_json
from omniglot_learning.experiment.data import IMAGE_SIZE, TrainEpisodes, augment, load_experiment_data
from omniglot_learning.experiment.evaluation import EpisodeEvaluator
from omniglot_learning.experiment.model import SpatialEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VALIDATION_SEED = 1729
PAPER_ACCURACY = 0.92


def read_json(path: Path) -> dict:
    """读取已归档的配置、数据指纹或结果。"""
    document = path.read_text(encoding="utf-8")
    values = json.loads(document)
    return values


def save_checkpoint(path: Path, payload: dict) -> None:
    """以同目录临时文件保存完整检查点，避免读取半写入的权重。"""
    temporary_path = path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def train_epoch(
    model: SpatialEncoder,
    images: torch.Tensor,
    sampler: TrainEpisodes,
    optimizer: torch.optim.AdamW,
    config: dict,
    epoch: int,
) -> tuple[float, float]:
    """每步重新抽取训练任务，返回该轮平均损失及查询准确率。"""
    model.train()
    rng = np.random.default_rng([config["seed"], epoch])
    torch.manual_seed(config["seed"] + 10000 + epoch)
    device = images.device
    episode_batch = config["episode_batch"]
    query_count = config["queries"]
    images_per_class = query_count + 1
    episode_targets = torch.arange(WAYS, device=device).repeat_interleave(query_count)
    targets = episode_targets.repeat(episode_batch)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device)
    for _ in range(config["steps"]):
        indices, labels = sampler.sample(rng, episode_batch)
        # 同一任务的支持、查询图同时旋转，辅助分类头为旋转后的类别使用独立编号。
        if config["quarter_turns"]:
            turns = rng.integers(0, 4, size=episode_batch)
        else:
            turns = np.zeros(episode_batch, dtype=int)
        orientation_offset = turns[:, None] * sampler.class_count
        labels = labels + orientation_offset
        image_indices = torch.as_tensor(indices.ravel(), device=device)
        image_batch = images[image_indices]
        rotations = torch.as_tensor(turns, device=device, dtype=torch.float32) * (math.pi / 2)
        rotations = rotations.repeat_interleave(WAYS * images_per_class)
        image_batch = augment(image_batch, config["affine"], rotations, config.get("elastic", 0.0))
        channels_last = image_batch.contiguous(memory_format=torch.channels_last)
        features, patches = model(channels_last)
        grouped = features.reshape(episode_batch, WAYS, images_per_class, -1)
        support_features = grouped[:, :, 0]
        query_features = grouped[:, :, 1:].flatten(1, 2)
        query_patches = None
        support_patches = None
        if patches is not None:
            grouped_patches = patches.reshape(episode_batch, WAYS, images_per_class, *patches.shape[1:])
            query_patches = grouped_patches[:, :, 1:].flatten(1, 2)
            support_patches = grouped_patches[:, :, 0]
        scores = model.similarities(query_features, support_features, query_patches, support_patches)
        logits = 18.0 * scores.reshape(-1, WAYS)
        loss = F.cross_entropy(logits, targets, label_smoothing=0.02)
        if config["aux_weight"]:
            class_labels = torch.as_tensor(labels, device=device).flatten()
            image_labels = class_labels.repeat_interleave(images_per_class)
            class_logits = model.training_logits(features)
            auxiliary_loss = F.cross_entropy(class_logits, image_labels)
            loss = loss + config["aux_weight"] * auxiliary_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach()
        predictions = logits.detach().argmax(dim=-1)
        total_correct += predictions.eq(targets).sum()
    mean_loss = float(total_loss / config["steps"])
    total_queries = config["steps"] * len(targets)
    accuracy = float(total_correct / total_queries)
    return mean_loss, accuracy


def train(args: argparse.Namespace) -> None:
    """训练新模型或从末轮恢复，并按固定验证任务保存最佳权重。"""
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
        write_json(run / "environment.json", {
            "started_utc": datetime.now(timezone.utc).isoformat(), "device": str(device),
            "torch": str(torch.__version__), "platform": platform.platform(), "precision": "float32",
            "encoder_parameters": sum(p.numel() for n, p in model.named_parameters() if not n.startswith("classifier.")),
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
        })
    print(f"{run} | {device} | {len(evaluator.indices)} unique validation images", flush=True)
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        progress = (epoch - 1) / max(1, config["epochs"] - 1)
        lr = config["lr"] * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss, train_accuracy = train_epoch(model, images, sampler, optimizer, config, epoch)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        scores = evaluator.scores(model, images)
        validation = evaluator.summary(scores)
        validation_logits = (18.0 * scores).flatten(0, 1)
        validation_targets = evaluator.targets.flatten()
        validation_loss = float(F.cross_entropy(validation_logits, validation_targets))
        seconds = time.perf_counter() - start
        history.append({
            "epoch": epoch, "loss": loss, "train_accuracy": train_accuracy, "lr": lr,
            "validation_correct": validation["correct"], "validation_accuracy": validation["accuracy"],
            "validation_loss": validation_loss, "seconds": seconds,
        })
        # 同正确数时优先采用交叉熵更低的检查点。
        key = (validation["correct"], -validation_loss)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            save_checkpoint(run / "best.pt", {"model": model.state_dict(), "epoch": epoch})
            validation["epoch"] = epoch
            validation["selection_loss"] = validation_loss
            write_json(run / "validation.json", validation)
        save_checkpoint(run / "last.pt", {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "best_epoch": best_epoch, "best_key": best_key,
        })
        write_history(run / "history.csv", history)
        print(f"epoch {epoch:02d} | train {train_accuracy:.2%} | val {validation['accuracy']:.2%} | "
              f"loss {loss:.4f} | {seconds:.1f}s | best {best_epoch}", flush=True)
        if seconds > config["epoch_budget"]:
            print(f"Epoch exceeded the {config['epoch_budget']}s budget. Ending this run.", flush=True)
            break
        if epoch - best_epoch >= config["patience"]:
            break
    timings = [row["seconds"] for row in history]
    write_json(run / "training.json", {
        "epochs": len(history), "best_epoch": best_epoch, "epoch_seconds_median": median(timings),
        "epoch_seconds_max": max(timings), "total_epoch_seconds": sum(timings),
        "images_per_epoch": config["steps"] * config["episode_batch"] * WAYS * (config["queries"] + 1),
        "steps_per_epoch": config["steps"], "epoch_budget_seconds": config["epoch_budget"],
        "within_epoch_budget": max(timings) <= config["epoch_budget"],
    })


def evaluate(args: argparse.Namespace) -> None:
    """在指定划分用已选权重评估，或复核正式测试的逐题预测。"""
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
    print(f"{args.split} | {args.views} | {summary['correct']}/{summary['queries']} | {summary['accuracy']:.2%}", flush=True)


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """定义同字母表训练及指定视图的评估参数。"""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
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
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run-dir", "--run", dest="run", type=Path, required=True, help="已有运行的归档路径")
    evaluation.add_argument("--data-dir", "--data", dest="data", type=Path, help="评估时原始数据的新位置")
    evaluation.add_argument("--split", choices=("validation", "test"), required=True)
    evaluation.add_argument("--views", choices=("single", "three", "quarter", "quarter-three"), default="single")
    evaluation.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="cpu")
    evaluation.add_argument("--diagnostic-dir", type=Path, help="正式测试锁定后，另存其它视图的诊断结果")
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """核查参数，再执行训练或评估。"""
    parser = build_parser(prog)
    args = parser.parse_args(argv)
    if args.command == "train":
        training_counts = (args.epochs, args.steps, args.patience, args.episode_batch, args.width)
        if not 1 <= args.queries <= 11 or min(training_counts) < 1:
            parser.error("Training counts must be positive, with 1–11 distinct queries per class")
        if not 0 <= args.local_weight <= 1 or min(args.epoch_budget, args.lr) <= 0:
            parser.error("Local weight must be between 0 and 1, learning rate and time budget must be positive")
        if args.learned_relation and not args.local_weight:
            parser.error("The learned relation requires a positive local weight")
        train(args)
    else:
        try:
            evaluate(args)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
