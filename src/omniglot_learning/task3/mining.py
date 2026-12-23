"""在训练划分内按共享编码器的平方距离采样半困难负例。"""

import random

import torch

from ..common.data import Split
from .data import TripletRecord


MINING_BATCH_SIZE = 256


def _group_candidates_by_positive(split: Split) -> dict[int, tuple[int, ...]]:
    """对每个可能的正例，索引同字母表、同书写编号的全部候选图。

    一个候选组内每个字符恰有一张图。同一组的正例共享一个有序索引元组，
    挖掘时按组复用候选嵌入并通过正例自身的索引排除同类。
    Args:
        split (Split): 提供字符与书写编号的训练划分。
    Returns:
        dict[int, tuple[int, ...]]: 每张图对应的同组候选图像索引元组。
    """
    candidates_by_positive = {}
    for alphabet, characters in split.alphabets.items():
        class_names = sorted(characters)
        drawers = split.drawers_by_alphabet[alphabet]
        for drawer in drawers:
            candidate_indices = []
            for class_name in class_names:
                image_index = characters[class_name][drawer]
                candidate_indices.append(image_index)
            candidates = tuple(candidate_indices)
            for image_index in candidates:
                candidates_by_positive[image_index] = candidates
    return candidates_by_positive


def _semi_hard_mask(
    embeddings: torch.Tensor,
    anchor_rows: list[int],
    positive_rows: list[int],
    candidate_rows: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """为一批锚点和同组候选计算半困难掩码，第二维与候选索引顺序一致。
    Args:
        embeddings (torch.Tensor): 训练图像的二维嵌入缓存。
        anchor_rows (list[int]): 批次内各锚图在缓存中的行号。
        positive_rows (list[int]): 批次内各正例在缓存中的行号。
        candidate_rows (torch.Tensor): 同组候选图在缓存中的行号。
        margin (float): 三元组损失的平方距离间隔。
    Returns:
        torch.Tensor: 形状为 [锚点数, 候选数] 的布尔半困难掩码。
    """
    anchor_indices = torch.tensor(anchor_rows, device=embeddings.device)
    positive_indices = torch.tensor(positive_rows, device=embeddings.device)
    h_a = embeddings[anchor_indices]
    h_p = embeddings[positive_indices]
    h_n = embeddings[candidate_rows]
    positive_difference = h_a - h_p
    # 插入候选维度，逐个计算批次中每个锚点到全部候选的距离。
    negative_difference = h_a[:, None, :] - h_n[None, :, :]
    d_ap = positive_difference.square().sum(dim=-1)
    d_an = negative_difference.square().sum(dim=-1)
    d_ap_by_candidate = d_ap[:, None]

    # 三元组模型中的 d_ap 和 d_an 均为平方距离。两端使用严格不等式。
    farther_than_positive = d_an > d_ap_by_candidate
    inside_margin = d_an < d_ap_by_candidate + margin
    different_class = positive_indices[:, None] != candidate_rows[None, :]
    eligible = farther_than_positive & inside_margin & different_class
    return eligible


@torch.inference_mode()
def mine_semi_hard_negatives(
    split: Split,
    records: list[TripletRecord],
    embeddings: torch.Tensor,
    image_rows: dict[int, int],
    margin: float,
    fraction: float,
    seed: int,
) -> tuple[list[TripletRecord], int, int]:
    """对指定比例的随机训练记录尝试替换负例，保留每条记录的锚点和正例。

    Args:
        split (Split): 提供候选字符和书写编号的训练划分。
        records (list[TripletRecord]): 当前轮在此划分内生成的随机三元组。
        embeddings (torch.Tensor): 训练图像的二维 FP32 嵌入缓存，每行对应一张图。
        image_rows (dict[int, int]): 训练图像索引到缓存行号的一一映射。
        margin (float): 三元组损失的平方距离间隔。
        fraction (float): 尝试挖掘的记录比例，实际尝试数向下取整。
        seed (int): 用于选取记录和随机抽取合格候选的独立种子。

    Returns:
        tuple[list[TripletRecord], int, int]: 挖掘后的完整记录、尝试数和命中数。
            抽中原负例且它符合半困难条件时也记为命中。没有合格候选则沿用原记录。

    Raises:
        ValueError: 划分不是训练集，或挖掘比例不在 [0, 1] 内。
    """
    if split.name != "train":
        raise ValueError("困难负例挖掘只允许使用训练划分")
    if not 0 <= fraction <= 1:
        raise ValueError("挖掘比例必须在 [0, 1] 内")
    mined_records = records.copy()
    attempts = int(len(records) * fraction)
    matched = 0
    if attempts == 0:
        return mined_records, attempts, matched

    rng = random.Random(seed)
    selected_positions = rng.sample(range(len(records)), attempts)
    candidates_by_positive = _group_candidates_by_positive(split)
    positions_by_candidates = {}
    # 只给抽中位置计算距离，并为共享候选的记录复用同一组索引。
    for position in selected_positions:
        record = records[position]
        candidates = candidates_by_positive[record.positive_index]
        if candidates not in positions_by_candidates:
            positions_by_candidates[candidates] = []
        positions_by_candidates[candidates].append(position)

    for candidates, positions in positions_by_candidates.items():
        candidate_rows = []
        for image_index in candidates:
            candidate_rows.append(image_rows[image_index])
        candidate_row_tensor = torch.tensor(candidate_rows, device=embeddings.device)
        for start in range(0, len(positions), MINING_BATCH_SIZE):
            batch_positions = positions[start:start + MINING_BATCH_SIZE]
            anchor_rows = []
            positive_rows = []
            for position in batch_positions:
                record = records[position]
                anchor_rows.append(image_rows[record.anchor_index])
                positive_rows.append(image_rows[record.positive_index])
            eligible = _semi_hard_mask(
                embeddings, anchor_rows, positive_rows, candidate_row_tensor, margin,
            )
            eligible_rows = eligible.cpu().tolist()
            for position, eligible_candidates in zip(batch_positions, eligible_rows, strict=True):
                valid_indices = []
                for image_index, is_eligible in zip(candidates, eligible_candidates, strict=True):
                    if is_eligible:
                        valid_indices.append(image_index)
                if valid_indices:
                    # 在整个半困难区间均匀抽取，避免反复使用距离最小的负例。
                    negative_index = rng.choice(valid_indices)
                    record = records[position]
                    mined_records[position] = TripletRecord(
                        anchor_index=record.anchor_index,
                        positive_index=record.positive_index,
                        negative_index=negative_index,
                    )
                    matched += 1

    return mined_records, attempts, matched
