"""计算成对验证指标和同字母表内的单样本识别结果。"""

import torch
from torch import nn
from torch.nn import functional as F

from ..common.data import Corpus, Episode
from ..common.pairs import PairDataset
from .model import KochSiamese


@torch.inference_mode()
def score_pairs(
    model: KochSiamese, pairs: PairDataset, batch_size: int, device: torch.device,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """每张图只编码一次，再计算所有成对验证分数和平均 BCE。

    Args:
        model (KochSiamese): 已训练的共享网络。
        pairs (PairDataset): 固定的验证或测试图像对。
        batch_size (int): 图像编码和特征评分的分批大小。
        device (torch.device): 模型所在的设备。

    Returns:
        tuple[float, torch.Tensor, torch.Tensor]: 平均 BCE、同类概率及真实标签。
            两个张量在 CPU 上，按图像对原顺序排列。

    Raises:
        ValueError: 图像对包含仿射增强副本。
    """
    model.eval()
    if pairs.affine_copies:
        raise ValueError("成对评估只使用原始预处理图像")
    first_indices = []
    second_indices = []
    for pair in pairs.pair_records:
        first_indices.append(pair.image_index_1)
        second_indices.append(pair.image_index_2)
    unique_indices = sorted(set(first_indices) | set(second_indices))
    embedding_batches = []
    for start in range(0, len(unique_indices), batch_size):
        indices = unique_indices[start:start + batch_size]
        images = pairs.corpus.images[indices].to(device)
        embedding_batches.append(model.backbone(images))
    embeddings = torch.cat(embedding_batches, dim=0)
    index_to_row = {}
    for row, index in enumerate(unique_indices):
        index_to_row[index] = row
    all_logits = []
    for start in range(0, len(first_indices), batch_size):
        stop = start + batch_size
        first_rows = []
        second_rows = []
        for first_index, second_index in zip(first_indices[start:stop], second_indices[start:stop]):
            first_rows.append(index_to_row[first_index])
            second_rows.append(index_to_row[second_index])
        h_1 = embeddings[first_rows]
        h_2 = embeddings[second_rows]
        logits = model.score_embeddings(h_1, h_2)
        all_logits.append(logits.cpu())
    logits = torch.cat(all_logits)
    labels = pairs.labels
    probabilities = torch.sigmoid(logits)
    mean_loss = F.binary_cross_entropy_with_logits(logits, labels).item()
    return mean_loss, probabilities, labels


def select_threshold(probabilities: torch.Tensor, labels: torch.Tensor) -> float:
    """在验证集上选择成对分类准确率最高的概率阈值。

    Args:
        probabilities (torch.Tensor): 非空的一维 CPU 张量，包含各图像对的同类概率。
        labels (torch.Tensor): 与概率顺序一致的一维 CPU 标签，1 表示同类，0 表示异类。

    Returns:
        float: 准确率最高的候选阈值。并列时优先选距 0.5 最近的阈值。
    """
    # 使用同一个阈值时，概率相同的图像对必须同时改变判定。
    unique_probabilities, group = torch.unique(probabilities, sorted=True, return_inverse=True)
    label_changes = 1 - 2 * labels.to(torch.int64)
    group_changes = torch.zeros(len(unique_probabilities), dtype=torch.int64)
    group_changes.scatter_add_(0, group, label_changes)
    # 初始状态把所有图像对判为同类，后续依序将概率较低的组翻为异类。
    initial_correct = int(labels.sum())
    cumulative_correct = initial_correct + torch.cumsum(group_changes, dim=0)
    candidates = [0.0]
    scores = [initial_correct]
    values = unique_probabilities.tolist()
    for index, value in enumerate(values):
        if index + 1 < len(values):
            threshold = (value + values[index + 1]) / 2
        else:
            threshold = 1.0 + 1e-12
        candidates.append(threshold)
        scores.append(int(cumulative_correct[index]))
    # 若 0.5 就能达到相同正确数，优先保留这个常规阈值。
    candidates.append(0.5)
    scores.append(int(((probabilities >= 0.5) == labels.bool()).sum()))
    best = max(scores)
    selected_threshold = 0.5
    best_distance = float("inf")
    for threshold, score in zip(candidates, scores):
        distance = abs(threshold - 0.5)
        if score == best and distance < best_distance:
            selected_threshold = threshold
            best_distance = distance
    return selected_threshold


def verification_accuracy(probabilities: torch.Tensor, labels: torch.Tensor, threshold: float) -> float:
    """按固定阈值计算同类与异类的二分类准确率。

    Args:
        probabilities (torch.Tensor): 按配对顺序排列的同类概率。
        labels (torch.Tensor): 与概率一一对应的真实二分类标签。
        threshold (float): 同类判定阈值，概率达到该值即判为同类。

    Returns:
        float: 正确判定数除以图像对总数。
    """
    predicted_same = probabilities.double() >= threshold
    correct = int((predicted_same == labels.bool()).sum())
    accuracy = correct / labels.numel()
    return accuracy


@torch.inference_mode()
def episode_probabilities(
    model: KochSiamese,
    query_images: torch.Tensor,
    support_images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """每张图只编码一次，再为查询图和候选图两两评分。

    Args:
        model (KochSiamese): 提供共享特征编码和图像对评分的网络。
        query_images (torch.Tensor): 形状为 (Q, 1, H, W) 的查询图。
        support_images (torch.Tensor): 形状为 (S, 1, H, W) 的候选图。
        device (torch.device): 模型所在的设备。

    Returns:
        torch.Tensor: 形状为 (Q, S) 的 CPU 概率矩阵，行和列分别保持查询与候选顺序。
    """
    model.eval()
    images = torch.cat((query_images, support_images), dim=0).to(device)
    embeddings = model.backbone(images)
    query_count = query_images.size(0)
    h_query = embeddings[:query_count]
    h_support = embeddings[query_count:]
    logits = model.score_embeddings(h_query.unsqueeze(1), h_support.unsqueeze(0))
    probabilities = torch.sigmoid(logits).cpu()
    return probabilities


@torch.inference_mode()
def evaluate_episodes(
    model: KochSiamese,
    corpus: Corpus,
    episodes: list[Episode],
    device: torch.device,
    keep_trials: bool = False,
) -> tuple[dict, list[dict]]:
    """在各查询组中选择同类概率最高的候选，并汇总识别结果。

    Args:
        model (KochSiamese): 待评估的共享编码器和评分层。
        corpus (Corpus): 预处理图像及与索引对应的原始路径。
        episodes (list[Episode]): 固定的 20-way 任务组，每组含 20 次查询。
        device (torch.device): 模型所在的计算设备。
        keep_trials (bool): 是否保存每次查询的候选概率、正确位置和预测位置。

    Returns:
        tuple[dict, list[dict]]: 总体与各字母表的结果，以及按查询顺序排列的记录。
            keep_trials 为 False 时，逐查询记录为空列表。
    """
    counts = {}
    trials = []
    for episode in episodes:
        if episode.alphabet not in counts:
            counts[episode.alphabet] = [0, 0]
        query_images = corpus.images[list(episode.query_indices)]
        support_images = corpus.images[list(episode.support_indices)]
        probabilities = episode_probabilities(model, query_images, support_images, device)
        predicted_indices = probabilities.argmax(dim=1).tolist()
        for row, prediction in enumerate(predicted_indices):
            target = episode.target_indices[row]
            is_correct = prediction == target
            counts[episode.alphabet][0] += int(is_correct)
            counts[episode.alphabet][1] += 1
            if keep_trials:
                query_index = episode.query_indices[row]
                trials.append({
                    "run": episode.run,
                    "alphabet": episode.alphabet,
                    "query_drawer": episode.query_drawer,
                    "support_drawer": episode.support_drawer,
                    "query_index": query_index,
                    "query_path": corpus.relative_paths[query_index],
                    "support_indices": list(episode.support_indices),
                    "support_classes": list(episode.support_class_names),
                    "probabilities": probabilities[row].tolist(),
                    "target": target,
                    "prediction": prediction,
                    "correct": is_correct,
                })
    total_correct = 0
    trial_count = 0
    per_alphabet = {}
    for alphabet, (correct, total) in sorted(counts.items()):
        total_correct += correct
        trial_count += total
        per_alphabet[alphabet] = {"correct": correct, "trials": total, "accuracy": correct / total}
    accuracy = total_correct / trial_count
    metrics = {
        "one_shot_accuracy": accuracy,
        "correct": total_correct,
        "trial_count": trial_count,
        "per_alphabet": per_alphabet,
    }
    return metrics, trials
