"""在固定的 Omniglot one-shot 查询组上评估共享嵌入的最近邻分类。"""

from collections.abc import Callable

import torch

from .data import Corpus, Episode

DISTANCE_METRICS = ("euclidean", "manhattan")


def candidate_distances(
    h_query: torch.Tensor, h_support: torch.Tensor, metric: str,
) -> torch.Tensor:
    """计算每张查询图到全部候选图的距离。

    Args:
        h_query (torch.Tensor): 形状为 (Q, D) 的查询嵌入。
        h_support (torch.Tensor): 形状为 (S, D) 的候选嵌入。
        metric (str): 欧氏距离 euclidean 或曼哈顿距离 manhattan。

    Returns:
        torch.Tensor: 形状为 (Q, S) 的距离矩阵，行列顺序与输入一致。

    Raises:
        ValueError: 距离名称不受支持。
    """
    if metric == "euclidean":
        order = 2
    elif metric == "manhattan":
        order = 1
    else:
        raise ValueError(f"未知的嵌入距离：{metric}")
    difference = h_query.unsqueeze(1) - h_support.unsqueeze(0)
    distances = torch.linalg.vector_norm(difference, ord=order, dim=-1)
    return distances


@torch.inference_mode()
def evaluate_nearest_neighbors(
    encoder: Callable[[torch.Tensor], torch.Tensor],
    corpus: Corpus,
    episodes: list[Episode],
    device: torch.device,
    metrics: tuple[str, ...] = DISTANCE_METRICS,
    keep_trials: bool = False,
) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """按距离最小的候选决定类别，并汇总各距离的总体和分字母表准确率。

    Args:
        encoder (Callable): 处于评估模式的图像编码方法，输入图像批次并返回二维嵌入。
        corpus (Corpus): 预处理图像及与索引对应的原始路径。
        episodes (list[Episode]): 非空的查询组序列，每组包含查询图、候选图和正确位置。
        device (torch.device): 模型所在的设备。
        metrics (tuple[str, ...]): 待评估的距离，多个距离共用同一次编码的结果。
        keep_trials (bool): 是否保留每次查询的候选距离、正确位置和预测位置。

    Returns:
        tuple[dict, dict]: 以距离名称为键的汇总指标及逐查询记录。若不保存记录，
            每种距离对应的记录列表为空。
    """
    counts = {}
    trials = {}
    for metric in metrics:
        counts[metric] = {}
        trials[metric] = []

    for episode in episodes:
        image_indices = list(episode.query_indices + episode.support_indices)
        images = corpus.images[image_indices].to(device)
        embeddings = encoder(images)
        query_count = len(episode.query_indices)
        h_query = embeddings[:query_count]
        h_support = embeddings[query_count:]
        for metric in metrics:
            distances = candidate_distances(h_query, h_support, metric).cpu()
            # argmin 在距离相同时取候选列表中最先出现的位置。
            predictions = distances.argmin(dim=1).tolist()
            alphabet_count = counts[metric].setdefault(episode.alphabet, [0, 0])
            for row, prediction in enumerate(predictions):
                target = episode.target_indices[row]
                is_correct = prediction == target
                alphabet_count[0] += int(is_correct)
                alphabet_count[1] += 1
                if keep_trials:
                    query_index = episode.query_indices[row]
                    trials[metric].append({
                        "run": episode.run,
                        "alphabet": episode.alphabet,
                        "query_drawer": episode.query_drawer,
                        "support_drawer": episode.support_drawer,
                        "query_index": query_index,
                        "query_path": corpus.relative_paths[query_index],
                        "support_indices": list(episode.support_indices),
                        "support_classes": list(episode.support_class_names),
                        "distances": distances[row].tolist(),
                        "target": target,
                        "prediction": prediction,
                        "correct": is_correct,
                    })

    results = {}
    for metric in metrics:
        total_correct = 0
        trial_count = 0
        per_alphabet = {}
        for alphabet, (correct, total) in sorted(counts[metric].items()):
            total_correct += correct
            trial_count += total
            per_alphabet[alphabet] = {"correct": correct, "trials": total, "accuracy": correct / total}
        accuracy = total_correct / trial_count
        results[metric] = {
            "one_shot_accuracy": accuracy,
            "correct": total_correct,
            "trial_count": trial_count,
            "per_alphabet": per_alphabet,
        }
    return results, trials
