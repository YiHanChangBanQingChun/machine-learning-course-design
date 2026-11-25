"""Inductive one-shot scoring for the Task 1 episode format."""

import torch
from torch.nn import functional as F

from omniglot_learning.common.data import Corpus, Episode
from omniglot_learning.common.prediction_statistics import wilson_interval
from omniglot_learning.experiment.model import SpatialEncoder


class EpisodeEvaluator:
    """缓存固定题目涉及的图像索引，在每道题内独立排序。
    通过共享嵌入表减少重复编码，支持单视图或三视图模式。
    """

    def __init__(self, episodes: list[Episode]) -> None:
        """将各题图像编号转换为共享嵌入表的行号。
        Args:
            episodes (list[Episode]): 题目列表。
        """
        self.episodes = episodes
        image_indices = set()
        for episode in episodes:
            image_indices.update(episode.query_indices)
            image_indices.update(episode.support_indices)
        indices = sorted(image_indices)
        self.indices = torch.tensor(indices)
        row_for = {index: row for row, index in enumerate(indices)}
        query_rows = []
        support_rows = []
        target_rows = []
        for episode in episodes:
            query_rows.append([row_for[index] for index in episode.query_indices])
            support_rows.append([row_for[index] for index in episode.support_indices])
            target_rows.append(episode.target_indices)
        self.queries = torch.tensor(query_rows)
        self.supports = torch.tensor(support_rows)
        self.targets = torch.tensor(target_rows)

    @torch.inference_mode()
    def scores(
        self, model: SpatialEncoder, images: torch.Tensor, views: str = "single",
    ) -> torch.Tensor:
        """为固定候选打分，并按指定视图组合取平均。
        Args:
            model (SpatialEncoder): 编码器模型。
            images (torch.Tensor): [batch, channel, height, width] 图像。
            views (str): 视图模式，可选 "single"、"three"、"quarter" 或 "quarter-three"。
        Returns:
            torch.Tensor: 每个候选的得分。
        """
        model.eval()
        quarter_turns = range(1)
        if views.startswith("quarter"):
            quarter_turns = range(4)
        use_three_views = views in {"three", "quarter-three"}
        view_scores = []
        for turn in quarter_turns:
            embeddings, patches = self._encode_images(model, images, turn, use_three_views)
            scores = self._score_episodes(model, embeddings, patches, images.device)
            view_scores.append(scores)
        stacked_scores = torch.stack(view_scores)
        mean_scores = stacked_scores.mean(dim=0)
        return mean_scores

    def _encode_images(
        self, model: SpatialEncoder, images: torch.Tensor, turn: int, use_three_views: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """将当前方向的图像编码一次，三视图模式在特征空间取平均。
        Args:
            model (SpatialEncoder): 编码器模型。
            images (torch.Tensor): [batch, channel, height, width] 图像。
            turn (int): 旋转次数，单位为 90°。
            use_three_views (bool): 是否使用三视图模式。
        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: 全局嵌入和局部特征（可选）。
        """
        embeddings = []
        patches = []
        if use_three_views:
            angles = torch.tensor([0, -0.14, 0.14], device=images.device)
            cosine = angles.cos()
            sine = angles.sin()
            zero = torch.zeros_like(cosine)
            coefficients = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=-1)
            theta = coefficients.reshape(3, 2, 3)
        for indices in self.indices.split(128):
            batch = images[indices.to(images.device)]
            if turn:
                batch = batch.rot90(turn, dims=(-2, -1))
            if use_three_views:
                repeats = batch.repeat(3, 1, 1, 1)
                transforms = theta.repeat_interleave(len(batch), dim=0)
                grid = F.affine_grid(transforms, repeats.shape, align_corners=False)
                transformed = F.grid_sample(repeats, grid, align_corners=False)
                encoded, local = model(transformed)
                global_views = encoded.reshape(3, len(batch), -1)
                encoded = F.normalize(global_views.mean(dim=0), dim=-1)
                if local is not None:
                    local_views = local.reshape(3, len(batch), *local.shape[1:])
                    local = F.normalize(local_views.mean(dim=0), dim=-1)
            else:
                encoded, local = model(batch)
            embeddings.append(encoded.cpu())
            if local is not None:
                patches.append(local.cpu())
        all_embeddings = torch.cat(embeddings)
        all_patches = None
        if patches:
            all_patches = torch.cat(patches)
        return all_embeddings, all_patches

    def _score_episodes(
        self,
        model: SpatialEncoder,
        embeddings: torch.Tensor,
        patches: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        """分组搬运查询和支持特征，限制局部两两比较的内存占用。
        Args:
            model (SpatialEncoder): 编码器模型。
            embeddings (torch.Tensor): [batch, feature] 全局嵌入。
            patches (torch.Tensor | None): [batch, patch, feature] 局部特征。
            device (torch.device): 计算设备。
        Returns:
            torch.Tensor: 每个候选的得分。"""
        score_batches = []
        for start in range(0, len(self.episodes), 8):
            group = slice(start, start + 8)
            queries = self.queries[group]
            supports = self.supports[group]
            query_features = embeddings[queries].to(device)
            support_features = embeddings[supports].to(device)
            query_patches = None
            support_patches = None
            if patches is not None:
                query_patches = patches[queries].to(device)
                support_patches = patches[supports].to(device)
            scores = model.similarities(query_features, support_features, query_patches, support_patches)
            score_batches.append(scores.cpu())
        all_scores = torch.cat(score_batches)
        return all_scores

    def summary(self, scores: torch.Tensor) -> dict:
        """统计总体正确数、准确率和分字母表计数。
        Args:
            scores (torch.Tensor): 每个候选的得分。
        Returns:
            dict: 总体正确数、准确率和分字母表计数。
        """
        correct = scores.argmax(dim=-1).eq(self.targets)
        count = int(correct.sum())
        total = correct.numel()
        rate = count / total
        by_alphabet = {}
        for episode, correct_in_run in zip(self.episodes, correct, strict=True):
            counts = by_alphabet.setdefault(episode.alphabet, {"correct": 0, "queries": 0})
            counts["correct"] += int(correct_in_run.sum())
            counts["queries"] += len(correct_in_run)
        interval = wilson_interval(count, total)
        summary = {
            "correct": count, "queries": total, "accuracy": rate,
            "wilson_95_query_level": interval,
            "by_alphabet": by_alphabet,
        }
        return summary

    def predictions(self, corpus: Corpus, scores: torch.Tensor) -> dict:
        """按固定题库顺序记录图像、候选分数和预测位置。
        Args:
            corpus (Corpus): 图像语料库。
            scores (torch.Tensor): 每个候选的得分。
        Returns:
            dict: 逐题预测结果。
        """
        trials = []
        for episode, run_scores in zip(self.episodes, scores.tolist(), strict=True):
            support_paths = [corpus.relative_paths[index] for index in episode.support_indices]
            for query, target, similarities in zip(episode.query_indices, episode.target_indices, run_scores, strict=True):
                predicted = max(range(len(similarities)), key=similarities.__getitem__)
                distances = [1.0 - score for score in similarities]
                trial = {
                    "run": episode.run,
                    "alphabet": episode.alphabet,
                    "query_drawer": episode.query_drawer,
                    "support_drawer": episode.support_drawer,
                    "query_path": corpus.relative_paths[query],
                    "support_paths": support_paths,
                    "support_indices": episode.support_indices,
                    "support_classes": episode.support_class_names,
                    "target_index": target,
                    "predicted_index": predicted,
                    "target": target,
                    "prediction": predicted,
                    "correct": predicted == target,
                    "distances": distances,
                }
                trials.append(trial)
        predictions = {"trials": trials}
        return predictions
