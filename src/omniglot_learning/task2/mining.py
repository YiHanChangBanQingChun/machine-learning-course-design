"""在训练划分内按共享编码器距离为异类对采样半困难负例。"""

import random

import torch

from ..common.data import Split
from ..common.pairs import PairRecord

MINING_BATCH_SIZE = 256


def _group_candidates_by_anchor(split: Split) -> dict[int, tuple[int, ...]]:
    """对每个可能的第一张图，索引同字母表、同书写编号的全部异类候选。

    一个候选组内每个字符恰有一张图。同一组的锚图共享一个有序索引元组，
    挖掘时按组复用候选嵌入并通过锚图自身的索引排除同类。
    Args:
        split (Split): 提供字符与书写编号的训练划分。
    Returns:
        dict[int, tuple[int, ...]]: 每张图对应的同组候选图像索引元组。
    """
    candidates_by_anchor = {}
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
                candidates_by_anchor[image_index] = candidates
    return candidates_by_anchor


def _semi_hard_mask(
    embeddings: torch.Tensor,
    anchor_rows: list[int],
    candidate_rows: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """为一批锚图和同组候选计算对比损失下的半困难掩码。

    异类对在欧氏距离低于间隔时才有梯度。半困难条件取 d < margin，
    并排除锚图自身，避免把同类图当成负例。
    Args:
        embeddings (torch.Tensor): 训练图像的二维嵌入缓存。
        anchor_rows (list[int]): 批次内各锚图在缓存中的行号。
        candidate_rows (torch.Tensor): 同组候选图在缓存中的行号。
        margin (float): 对比损失的欧氏距离间隔。
    Returns:
        torch.Tensor: 形状为 [锚图数, 候选数] 的布尔半困难掩码。
    """
    anchor_indices = torch.tensor(anchor_rows, device=embeddings.device)
    h_a = embeddings[anchor_indices]
    h_n = embeddings[candidate_rows]
    # 插入候选维度，逐个计算批次中每个锚图到全部候选的欧氏距离。
    difference = h_a[:, None, :] - h_n[None, :, :]
    distances = torch.linalg.vector_norm(difference, ord=2, dim=-1)
    different_image = anchor_indices[:, None] != candidate_rows[None, :]
    inside_margin = distances < margin
    eligible = different_image & inside_margin
    return eligible


@torch.inference_mode()
def mine_semi_hard_negative_pairs(
    split: Split,
    records: list[PairRecord],
    embeddings: torch.Tensor,
    image_rows: dict[int, int],
    margin: float,
    fraction: float,
    seed: int,
    *, preserve_drawer: bool = False,
) -> tuple[list[PairRecord], int, int]:
    """对指定比例的异类对尝试替换第二张图，保留每条记录的第一张图和标签。

    Args:
        split (Split): 提供候选字符和书写编号的训练划分。
        records (list[PairRecord]): 当前轮在此划分内生成的随机配对。
        embeddings (torch.Tensor): 训练图像的二维 FP32 嵌入缓存，每行对应一张图。
        image_rows (dict[int, int]): 训练图像索引到缓存行号的一一映射。
        margin (float): 对比损失的欧氏距离间隔。
        fraction (float): 尝试挖掘的异类对比例，实际尝试数向下取整。
        preserve_drawer (bool): 在共享锚图配对中保留原负例书写编号，并排除整个锚字符。
        seed (int): 用于选取记录和随机抽取合格候选的独立种子。

    Returns:
        tuple[list[PairRecord], int, int]: 挖掘后的完整记录、尝试数和命中数。
            抽中原负例且它仍落在半困难区间时也记为命中。没有合格候选则沿用原记录。

    Raises:
        ValueError: 划分不是训练集，或挖掘比例不在 [0, 1] 内。
    """
    if split.name != "train":
        raise ValueError("困难负例挖掘只允许使用训练划分")
    if not 0 <= fraction <= 1:
        raise ValueError("挖掘比例必须在 [0, 1] 内")
    mined_records = records.copy()
    negative_positions = [index for index, record in enumerate(records) if record.label == 0]
    attempts = int(len(negative_positions) * fraction)
    matched = 0
    if attempts == 0:
        return mined_records, attempts, matched

    rng = random.Random(seed)
    selected_positions = rng.sample(negative_positions, attempts)
    candidates_by_anchor = _group_candidates_by_anchor(split)
    # 跨编号时不能仅排除锚图本身。同一字符的不同写法都是正例。
    character_by_image = {}
    if preserve_drawer:
        for alphabet, characters in split.alphabets.items():
            for character, drawings in characters.items():
                for image_index in drawings.values():
                    character_by_image[image_index] = (alphabet, character)

    positions_by_candidates = {}
    for position in selected_positions:
        record = records[position]
        group_image = record.image_index_1
        if preserve_drawer:
            group_image = record.image_index_2
        candidates = candidates_by_anchor.get(group_image)
        if candidates is None:
            continue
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
            for position in batch_positions:
                anchor_rows.append(image_rows[records[position].image_index_1])
            eligible = _semi_hard_mask(
                embeddings, anchor_rows, candidate_row_tensor, margin,
            )
            eligible_rows = eligible.cpu().tolist()
            for position, eligible_candidates in zip(batch_positions, eligible_rows, strict=True):
                record = records[position]
                valid_indices = []
                for image_index, is_eligible in zip(candidates, eligible_candidates, strict=True):
                    if preserve_drawer and character_by_image[image_index] == character_by_image[record.image_index_1]:
                        continue
                    if is_eligible:
                        valid_indices.append(image_index)
                if valid_indices:
                    # 在半困难区间均匀抽取，避免反复使用距离最小的负例。
                    negative_index = rng.choice(valid_indices)
                    record = records[position]
                    mined_records[position] = PairRecord(
                        image_index_1=record.image_index_1,
                        image_index_2=negative_index,
                        label=0,
                    )
                    matched += 1

    return mined_records, attempts, matched
