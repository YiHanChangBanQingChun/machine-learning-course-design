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
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary_path = path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def train_epoch(model, images, sampler, optimizer, config, epoch):
    model.train()
    rng = np.random.default_rng([config["seed"], epoch])
    torch.manual_seed(config["seed"] + 10000 + epoch)
    device = images.device
    episode_batch = config["episode_batch"]
    queries = config["queries"]
    targets = torch.arange(WAYS, device=device).repeat_interleave(queries).repeat(episode_batch)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device)
    for _ in range(config["steps"]):
        indices, labels = sampler.sample(rng, episode_batch)
        turns = rng.integers(0, 4, size=episode_batch) if config["quarter_turns"] else np.zeros(episode_batch, dtype=int)
        labels = labels + turns[:, None] * sampler.class_count
        image_batch = images[torch.as_tensor(indices.ravel(), device=device)]
        rotations = torch.as_tensor(turns, device=device, dtype=torch.float32) * (math.pi / 2)
        rotations = rotations.repeat_interleave(WAYS * (queries + 1))
        image_batch = augment(image_batch, config["affine"], rotations, config.get("elastic", 0.0))
        features, patches = model(image_batch.contiguous(memory_format=torch.channels_last))
        grouped = features.reshape(episode_batch, WAYS, queries + 1, -1)
        supports = grouped[:, :, 0]
        queries_flat = grouped[:, :, 1:].flatten(1, 2)
        query_local = support_local = None
        if patches is not None:
            grouped_patches = patches.reshape(episode_batch, WAYS, queries + 1, *patches.shape[1:])
            query_local = grouped_patches[:, :, 1:].flatten(1, 2)
            support_local = grouped_patches[:, :, 0]
        logits = 18.0 * model.similarities(queries_flat, supports, query_local, support_local).reshape(-1, WAYS)
        loss = F.cross_entropy(logits, targets, label_smoothing=0.02)
        if config["aux_weight"]:
            expanded_labels = torch.as_tensor(labels, device=device).flatten().repeat_interleave(queries + 1)
            auxiliary = F.cross_entropy(model.training_logits(features), expanded_labels)
            loss = loss + config["aux_weight"] * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach()
        total_correct += logits.detach().argmax(dim=-1).eq(targets).sum()
    return float(total_loss / config["steps"]), float(total_correct / (config["steps"] * len(targets)))


def train(args: argparse.Namespace) -> None:
    run = args.run.resolve()
    if args.resume:
        config = read_json(run / "config.json")
        if (run / "metrics.json").exists():
            raise RuntimeError("This run has a formal test result. Start a separate run for further training.")
    else:
        config = {key: value for key, value in vars(args).items() if key not in {"command", "run", "resume"}}
        config["data"] = str(args.data.resolve())
        config["validation_seed"] = VALIDATION_SEED
        if (run / "config.json").exists():
            raise FileExistsError(f"Run already exists: {run}")
    device = select_device(config["device"])
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    corpus, train_split, validation_split, test_split = load_experiment_data(Path(config["data"]), config.get("image_size", IMAGE_SIZE))
    split = describe_data(corpus, (train_split, validation_split, test_split))
    sampler = TrainEpisodes(train_split, config["queries"])
    config["classes"] = sampler.class_count * (4 if config["quarter_turns"] else 1)
    model = SpatialEncoder(
        config["classes"], config["width"], config.get("local_weight", 0.0),
        config.get("image_size", IMAGE_SIZE), config.get("learned_relation", False),
    ).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    # Use the same selection bank for each training seed and recipe.
    evaluator = EpisodeEvaluator(build_episodes(validation_split, config["validation_rounds"], config["validation_seed"]))
    images = corpus.images.to(device)
    history = []
    best_epoch = 0
    best_key = (-1, -math.inf)
    if args.resume:
        if split != read_json(run / "split.json"):
            raise ValueError("The data fingerprint differs from the original run")
        state = torch.load(run / "last.pt", weights_only=True, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_epoch = state["best_epoch"]
        best_key = tuple(state["best_key"])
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
        val_loss = float(F.cross_entropy((18.0 * scores).flatten(0, 1), evaluator.targets.flatten()))
        seconds = time.perf_counter() - start
        history.append({
            "epoch": epoch, "loss": loss, "train_accuracy": train_accuracy, "lr": lr,
            "validation_correct": validation["correct"], "validation_accuracy": validation["accuracy"],
            "validation_loss": val_loss, "seconds": seconds,
        })
        key = (validation["correct"], -val_loss)
        if key > best_key:
            best_key, best_epoch = key, epoch
            save_checkpoint(run / "best.pt", {"model": model.state_dict(), "epoch": epoch})
            write_json(run / "validation.json", {**validation, "epoch": epoch, "selection_loss": val_loss})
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
    run = args.run.resolve()
    config = read_json(run / "config.json")
    device = select_device(args.device)
    torch.set_num_threads(4)
    corpus, train_split, validation_split, test_split = load_experiment_data(Path(config["data"]), config.get("image_size", IMAGE_SIZE))
    split = describe_data(corpus, (train_split, validation_split, test_split))
    if split != read_json(run / "split.json"):
        raise ValueError("The data fingerprint differs from the original run")
    checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    model = SpatialEncoder(
        config["classes"], config["width"], config.get("local_weight", 0.0),
        config.get("image_size", IMAGE_SIZE), config.get("learned_relation", False),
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
    summary = {**evaluator.summary(scores), "epoch": checkpoint["epoch"], "views": args.views, "device": str(device)}
    if args.split == "test":
        destination = run / "metrics.json"
        if destination.exists():
            if read_json(destination)["views"] != args.views or not (run / "predictions.json").exists():
                raise RuntimeError("A different formal test is already recorded in this run")
            archived = read_json(run / "predictions.json")["trials"]
            replayed = evaluator.predictions(corpus, scores)["trials"]
            keys = ("run", "query_path", "support_paths", "target_index", "predicted_index")
            if any(any(old[key] != new[key] for key in keys) for old, new in zip(archived, replayed, strict=True)):
                raise ValueError("Replay differs from the archived test predictions")
            print("All archived Lake trial predictions reproduced.")
        else:
            summary["trial_count"] = summary["queries"]
            summary["one_shot_accuracy"] = summary["accuracy"]
            summary["koch_2015_reported_accuracy"] = PAPER_ACCURACY
            summary["difference_percentage_points"] = 100 * (summary["accuracy"] - PAPER_ACCURACY)
            write_json(run / "predictions.json", evaluator.predictions(corpus, scores))
            write_json(destination, summary)
    else:
        write_json(run / f"validation-{args.views}.json", summary)
    print(f"{args.split} | {args.views} | {summary['correct']}/{summary['queries']} | {summary['accuracy']:.2%}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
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
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--split", choices=("validation", "test"), required=True)
    evaluation.add_argument("--views", choices=("single", "three", "quarter", "quarter-three"), default="single")
    evaluation.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.command == "train":
        if not 1 <= args.queries <= 11 or min(args.epochs, args.steps, args.patience, args.episode_batch, args.width) < 1:
            parser.error("Training counts must be positive, with 1–11 distinct queries per class")
        if not 0 <= args.local_weight <= 1 or min(args.epoch_budget, args.lr) <= 0:
            parser.error("Local weight must be between 0 and 1, learning rate and time budget must be positive")
        if args.learned_relation and not args.local_weight:
            parser.error("The learned relation requires a positive local weight")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
