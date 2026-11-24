"""Inductive one-shot scoring for the Task 1 episode format."""

import torch
from torch.nn import functional as F

from omniglot_learning.common.data import Corpus, Episode
from omniglot_learning.common.prediction_statistics import wilson_interval
from omniglot_learning.experiment.model import SpatialEncoder


class EpisodeEvaluator:
    def __init__(self, episodes: list[Episode]) -> None:
        self.episodes = episodes
        indices = sorted({index for ep in episodes for index in (*ep.query_indices, *ep.support_indices)})
        self.indices = torch.tensor(indices)
        row_for = {index: row for row, index in enumerate(indices)}
        self.queries = torch.tensor([[row_for[index] for index in ep.query_indices] for ep in episodes])
        self.supports = torch.tensor([[row_for[index] for index in ep.support_indices] for ep in episodes])
        self.targets = torch.tensor([ep.target_indices for ep in episodes])

    @torch.inference_mode()
    def scores(
        self, model: SpatialEncoder, images: torch.Tensor, views: str = "single",
    ) -> torch.Tensor:
        model.eval()
        quarter_turns = range(4) if views.startswith("quarter") else range(1)
        use_three_views = views in {"three", "quarter-three"}
        scores = []
        for turn in quarter_turns:
            encoded = self._encode_images(model, images, turn, use_three_views)
            scores.append(self._score_episodes(model, *encoded, images.device))
        return torch.stack(scores).mean(0)

    def _encode_images(self, model, images, turn, use_three_views):
        embeddings = []
        patches = []
        if use_three_views:
            angles = torch.tensor([0, -0.14, 0.14], device=images.device)
            cos, sin = angles.cos(), angles.sin()
            zero = torch.zeros_like(cos)
            theta = torch.stack((cos, -sin, zero, sin, cos, zero), dim=-1).reshape(3, 2, 3)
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
                encoded = F.normalize(encoded.reshape(3, len(batch), -1).mean(0), dim=-1)
                if local is not None:
                    local = F.normalize(local.reshape(3, len(batch), *local.shape[1:]).mean(0), dim=-1)
            else:
                encoded, local = model(batch)
            embeddings.append(encoded.cpu())
            if local is not None:
                patches.append(local.cpu())
        return torch.cat(embeddings), torch.cat(patches) if patches else None

    def _score_episodes(self, model, embeddings, patches, device):
        scores = []
        for start in range(0, len(self.episodes), 8):
            group = slice(start, start + 8)
            queries, supports = self.queries[group], self.supports[group]
            scores.append(model.similarities(
                embeddings[queries].to(device), embeddings[supports].to(device),
                patches[queries].to(device) if patches is not None else None,
                patches[supports].to(device) if patches is not None else None,
            ).cpu())
        return torch.cat(scores)

    def summary(self, scores: torch.Tensor) -> dict:
        correct = scores.argmax(dim=-1).eq(self.targets)
        count, total = int(correct.sum()), correct.numel()
        rate = count / total
        by_alphabet = {}
        for episode, correct_in_run in zip(self.episodes, correct, strict=True):
            counts = by_alphabet.setdefault(episode.alphabet, {"correct": 0, "queries": 0})
            counts["correct"] += int(correct_in_run.sum())
            counts["queries"] += len(correct_in_run)
        return {
            "correct": count, "queries": total, "accuracy": rate,
            "wilson_95_query_level": wilson_interval(count, total),
            "by_alphabet": by_alphabet,
        }

    def predictions(self, corpus: Corpus, scores: torch.Tensor) -> dict:
        trials = []
        for episode, run_scores in zip(self.episodes, scores.tolist(), strict=True):
            support_paths = [corpus.relative_paths[index] for index in episode.support_indices]
            for query, target, similarities in zip(episode.query_indices, episode.target_indices, run_scores, strict=True):
                predicted = max(range(len(similarities)), key=similarities.__getitem__)
                trials.append({
                    "run": episode.run, "alphabet": episode.alphabet,
                    "query_drawer": episode.query_drawer, "support_drawer": episode.support_drawer,
                    "query_path": corpus.relative_paths[query], "support_paths": support_paths,
                    "support_indices": episode.support_indices, "support_classes": episode.support_class_names,
                    "target_index": target, "predicted_index": predicted,
                    "target": target, "prediction": predicted, "correct": predicted == target,
                    "distances": [1.0 - score for score in similarities],
                })
        return {"trials": trials}
