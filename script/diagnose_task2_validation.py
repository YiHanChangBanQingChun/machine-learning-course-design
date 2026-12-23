"""用同一批未增强验证题比较任务 2 的最佳与末轮 CNN 权重，只写标准输出。"""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from omniglot_learning.common.backbone import ARCHITECTURE_IMAGE_SIZES
from omniglot_learning.common.data import build_episodes, load_data
from omniglot_learning.common.nearest_neighbor import evaluate_nearest_neighbors
from omniglot_learning.common.runtime import describe_data
from omniglot_learning.task2.model import ContrastiveSiamese


def summarize(trials):
    """分别计算正确类、最近异类的平均距离，以及二者的有符号差。
    Args:
        trials (list[dict]): 逐题预测记录，含候选距离和正确位置。
    Returns:
        dict: 正确题数、查询总数及三类平均距离指标。
    """
    positives = []
    negatives = []
    gaps = []
    correct = 0
    for trial in trials:
        distances = trial["distances"].copy()
        positive = distances.pop(trial["target"])
        negative = min(distances)
        positives.append(positive)
        negatives.append(negative)
        gaps.append(negative - positive)
        correct += int(trial["correct"])
    result = {
        "correct": correct,
        "queries": len(trials),
        "mean_true_distance": mean(positives),
        "mean_nearest_wrong_distance": mean(negatives),
        "mean_rank_gap": mean(gaps),
    }
    return result


def main():
    """检查归档签名和停止状态，按原题与额外等额字母表查询各复核两套权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="已完成的 CNN 任务 2 运行目录")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Omniglot 数据根目录")
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    signature = state["signature"]
    if signature["task"] != "contrastive" or not state["stop_reason"]:
        parser.error("需要已完成的任务 2 检查点")
    architecture = signature["architecture"]
    if architecture not in ARCHITECTURE_IMAGE_SIZES:
        parser.error("此诊断使用 CNN 骨干")
    size = ARCHITECTURE_IMAGE_SIZES[architecture]
    corpus, train, validation, test = load_data(args.data_dir, size)
    description = describe_data(corpus, (train, validation, test))
    if description["sha256"] != signature["data_sha256"]:
        parser.error("数据指纹与归档不一致")

    # 原题严格复用训练的调用方式。额外题按字母表轮流生成，每表 12 组。
    # 只更换验证查询组合，所有模型共用相同图像池和题目顺序。
    seed = signature["seed"]
    sets = {
        "original": build_episodes(validation, 16, seed + 2),
        "balanced": build_episodes(validation, 12 * len(validation.alphabets), seed + 10000),
    }
    model = ContrastiveSiamese(signature["embedding_dim"], architecture=architecture)
    model.eval()
    report = {"best_epoch": state["best_validation"]["best_epoch"], "last_epoch": len(state["history"])}
    for name, episodes in sets.items():
        result = {}
        rows = {}
        for label, key in (("best", "best_model"), ("last", "model")):
            model.load_state_dict(state[key])
            _, predictions = evaluate_nearest_neighbors(
                model.encode, corpus, episodes, torch.device("cpu"), ("euclidean",), keep_trials=True,
            )
            rows[label] = predictions["euclidean"]
            result[label] = summarize(rows[label])
        lost = 0
        gained = 0
        for best, last in zip(rows["best"], rows["last"], strict=True):
            if best["correct"] and not last["correct"]:
                lost += 1
            if last["correct"] and not best["correct"]:
                gained += 1
        result["correct_to_wrong"] = lost
        result["wrong_to_correct"] = gained
        report[name] = result
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
