"""同字母表 20-way 1-shot 情景训练与辅助分类损失。"""

import math

import numpy as np
import torch
from torch.nn import functional as F

from omniglot_learning.common.data import WAYS

from .data import TrainEpisodes, augment
from .model import SpatialEncoder

EPISODE_LOGIT_SCALE = 18.0
LABEL_SMOOTHING = 0.02


def train_epoch(
    model: SpatialEncoder,
    images: torch.Tensor,
    sampler: TrainEpisodes,
    optimizer: torch.optim.AdamW,
    config: dict,
    epoch: int,
) -> tuple[float, float]:
    """训练一轮，返回总损失的步均值与情景查询准确率。

    每一步抽取一批独立的 20-way 情景。每个类别的首张图是支持图，
    其余是查询图。情景内使用局部类别号，辅助分类使用训练集全局类号。

    Args:
        model (SpatialEncoder): 共享图像编码器与训练辅助分类头。
        images (torch.Tensor): 预处理后的全部图像，形状为 [N, 1, H, W]。
        sampler (TrainEpisodes): 只从训练划分抽样的情景采样器。
        optimizer (torch.optim.AdamW): 更新模型参数的 AdamW 优化器。
        config (dict): 已归档的训练配置。
        epoch (int): 从 1 开始的训练轮次，用于确定本轮随机数流。

    Returns:
        tuple[float, float]: 每步平均损失与情景查询准确率。
    """
    model.train()
    training_seed = config["seed"]
    rng = np.random.default_rng([training_seed, epoch])
    augmentation_seed = training_seed + 10000 + epoch
    torch.manual_seed(augmentation_seed)

    device = images.device
    episode_batch = config["episode_batch"]
    queries_per_class = config["queries"]
    images_per_class = queries_per_class + 1
    images_per_episode = WAYS * images_per_class
    steps_per_epoch = config["steps"]
    auxiliary_weight = config["aux_weight"]

    # 展平顺序为情景、类别、查询。每个类号连续出现 queries_per_class 次。
    class_positions = torch.arange(WAYS, device=device)
    episode_targets = class_positions.repeat_interleave(queries_per_class)
    query_targets = episode_targets.repeat(episode_batch)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device)

    for _ in range(steps_per_epoch):
        image_indices, class_labels = sampler.sample(rng, episode_batch)
        if config["quarter_turns"]:
            quarter_turns = rng.integers(0, 4, size=episode_batch)
        else:
            quarter_turns = np.zeros(episode_batch, dtype=int)

        # 同一任务的支持与查询共享旋转方向。辅助分类将不同方向视为不同类别。
        class_offsets = quarter_turns[:, None] * sampler.class_count
        oriented_class_labels = class_labels + class_offsets
        flat_indices = torch.as_tensor(image_indices.ravel(), device=device)
        episode_images = images[flat_indices]
        angles = torch.as_tensor(quarter_turns, device=device, dtype=torch.float32)
        angles = angles * (math.pi / 2)
        image_angles = angles.repeat_interleave(images_per_episode)
        augmented_images = augment(
            episode_images, config["affine"], image_angles, config.get("elastic", 0.0),
        )
        model_inputs = augmented_images.contiguous(memory_format=torch.channels_last)
        embeddings, patch_descriptors = model(model_inputs)

        # 恢复情景维度，沿类别内的图像轴分开支持图与查询图。
        grouped_embeddings = embeddings.reshape(episode_batch, WAYS, images_per_class, -1)
        support_embeddings = grouped_embeddings[:, :, 0]
        query_embeddings = grouped_embeddings[:, :, 1:].flatten(1, 2)
        support_descriptors = None
        query_descriptors = None
        if patch_descriptors is not None:
            patch_shape = patch_descriptors.shape[1:]
            grouped_descriptors = patch_descriptors.reshape(
                episode_batch, WAYS, images_per_class, *patch_shape,
            )
            support_descriptors = grouped_descriptors[:, :, 0]
            query_descriptors = grouped_descriptors[:, :, 1:].flatten(1, 2)

        similarities = model.similarities(
            query_embeddings, support_embeddings, query_descriptors, support_descriptors,
        )
        flat_similarities = similarities.reshape(-1, WAYS)
        episode_logits = EPISODE_LOGIT_SCALE * flat_similarities
        episode_loss = F.cross_entropy(episode_logits, query_targets, label_smoothing=LABEL_SMOOTHING)
        loss = episode_loss
        if auxiliary_weight:
            flat_class_labels = oriented_class_labels.ravel()
            training_labels = torch.as_tensor(flat_class_labels, device=device)
            image_targets = training_labels.repeat_interleave(images_per_class)
            class_logits = model.training_logits(embeddings)
            auxiliary_loss = F.cross_entropy(class_logits, image_targets)
            loss = episode_loss + auxiliary_weight * auxiliary_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach()
        predicted_classes = episode_logits.detach().argmax(dim=-1)
        total_correct += predicted_classes.eq(query_targets).sum()

    total_queries = steps_per_epoch * query_targets.numel()
    mean_loss = float(total_loss / steps_per_epoch)
    accuracy = float(total_correct / total_queries)
    return mean_loss, accuracy
