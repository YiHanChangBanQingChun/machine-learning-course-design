"""核对任务 2/3 精修新增的逐轮重采样与轮内验证接口。"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from omniglot_learning.common.batches import BatchedTrainingPairs
from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.common.pairs import PairDataset

from omniglot_learning.task2.config import load_contrastive_config
from omniglot_learning.task2.experiment import checkpoint_signature as contrastive_signature
from omniglot_learning.task2.experiment import pair_sampling_seed
from omniglot_learning.task3.config import load_triplet_config
from omniglot_learning.task3.experiment import checkpoint_signature as triplet_signature
from omniglot_learning.task3.experiment import train_epoch as triplet_train_epoch
from omniglot_learning.task3.model import TripletNetwork


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ContrastivePairSamplingTests(unittest.TestCase):
    """逐轮重采样只在启用时写入归档和检查点签名。"""

    def test_fixed_sampling_keeps_the_legacy_signature(self) -> None:
        """未启用逐轮重采样时，快照和签名都不出现新字段。"""
        config = load_contrastive_config(PROJECT_ROOT / "configs/task2/paper81_affine.toml", PROJECT_ROOT)
        self.assertEqual(config.pair_sampling, "fixed")
        self.assertNotIn("pair_sampling", config.snapshot())
        signature = contrastive_signature(config, {"sha256": "fixture"})
        self.assertNotIn("pair_sampling", signature)
        self.assertNotIn("validation_interval_batches", signature)

    def test_epoch_random_sampling_changes_archived_settings(self) -> None:
        """逐轮重采样记录自己的快照字段和检查点签名。"""
        config = load_contrastive_config(PROJECT_ROOT / "configs/task2/paper81_affine_epoch_random.toml", PROJECT_ROOT)
        self.assertEqual(config.pair_sampling, "epoch_random")
        self.assertEqual(config.validation_interval_batches, 1319)
        self.assertEqual(config.training.max_epochs, 60)
        self.assertIn("pair_sampling", config.snapshot())
        signature = contrastive_signature(config, {"sha256": "fixture"})
        self.assertEqual(signature["pair_sampling"], "epoch_random")
        self.assertEqual(signature["validation_interval_batches"], 1319)

    def test_pair_seed_is_stable_for_fixed_and_changes_per_epoch(self) -> None:
        """固定模式各轮同种子，逐轮模式每轮派生不同种子。"""
        config = load_contrastive_config(PROJECT_ROOT / "configs/task2/paper81_affine.toml", PROJECT_ROOT)
        self.assertEqual(pair_sampling_seed(config, 1), config.seed)
        self.assertEqual(pair_sampling_seed(config, 9), config.seed)
        dynamic = replace(config, pair_sampling="epoch_random")
        seeds = [pair_sampling_seed(dynamic, epoch) for epoch in (1, 2, 3)]
        self.assertEqual(seeds, [config.seed + 2000 * epoch for epoch in (1, 2, 3)])
        self.assertEqual(len(set(seeds)), 3)

    def test_invalid_pair_sampling_is_rejected(self) -> None:
        """未知采样模式在读取配置时被拒绝。"""
        text = (PROJECT_ROOT / "configs/task2/paper81_affine.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(text.replace("[training]\n", 'pair_sampling = "unknown"\n\n[training]\n'), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_contrastive_config(path, PROJECT_ROOT)


class TripletBatchValidationTests(unittest.TestCase):
    """轮内验证只在启用时进入归档，并复用批次回调。"""

    def test_default_config_keeps_the_legacy_signature(self) -> None:
        """未启用轮内验证时，快照和签名都不出现新字段。"""
        config = load_triplet_config(PROJECT_ROOT / "configs/task3/paper81.toml", PROJECT_ROOT)
        self.assertEqual(config.validation_interval_batches, 0)
        self.assertNotIn("validation_interval_batches", config.snapshot())
        signature = triplet_signature(config, {"sha256": "fixture"})
        self.assertNotIn("validation_interval_batches", signature)

    def test_batch_validation_config_records_the_interval(self) -> None:
        """轮内验证组的快照和签名记录批次间隔。"""
        config = load_triplet_config(PROJECT_ROOT / "configs/task3/paper81_batch_validation.toml", PROJECT_ROOT)
        self.assertEqual(config.validation_interval_batches, 1318)
        self.assertEqual(config.training.train_triplets, 75000)
        self.assertEqual(config.snapshot()["validation_interval_batches"], 1318)
        signature = triplet_signature(config, {"sha256": "fixture"})
        self.assertEqual(signature["validation_interval_batches"], 1318)

    def test_negative_interval_is_rejected(self) -> None:
        """负的批次间隔在读取配置时被拒绝。"""
        text = (PROJECT_ROOT / "configs/task3/paper81.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(
                text.replace("[training]\n", "validation_interval_batches = -1\n\n[training]\n"), encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_triplet_config(path, PROJECT_ROOT)

    def test_train_epoch_reports_batch_indices(self) -> None:
        """批次回调按从 1 开始的批次编号触发，供轮内验证使用。"""
        torch.manual_seed(0)
        model = TripletNetwork(embedding_dim=8, architecture="spatial28")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        batches = [(torch.rand(4, 1, 28, 28), torch.rand(4, 1, 28, 28), torch.rand(4, 1, 28, 28)) for _ in range(3)]
        visited = []
        loss = triplet_train_epoch(
            model, batches, optimizer, torch.device("cpu"), 0.5, None, visited.append,
        )
        self.assertEqual(visited, [1, 2, 3])
        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())


class BatchedPairRefreshTests(unittest.TestCase):
    """逐轮重采样复用已上传的图像库，只替换配对与仿射矩阵。"""

    def test_update_reuses_the_image_cache(self) -> None:
        """更新配对池后图像张量不变，标签和可迭代批次随新池变化。"""
        pixels = torch.rand(8, 1, 28, 28)
        corpus = Corpus(pixels, tuple(f"image-{index}.png" for index in range(8)))
        characters = {"character01": {1: 0, 2: 1}, "character02": {1: 2, 2: 3}}
        split = Split("train", {"Alphabet": characters}, {"Alphabet": (1, 2)})
        first = PairDataset(corpus, split, 4, seed=1, affine_copies=1)
        second = PairDataset(corpus, split, 4, seed=2, affine_copies=1)
        batches = BatchedTrainingPairs(first, torch.device("cpu"))
        images = batches.groups.images
        batches.update(second)
        self.assertIs(batches.groups.images, images)
        self.assertEqual(batches.groups.count, 8)
        torch.testing.assert_close(batches.labels, second.labels[:4])
        settings = SimpleNamespace(batch_size=2, num_workers=0)
        produced = list(batches.batches(settings, 5))
        self.assertEqual(len(produced), 4)
        self.assertEqual(sum(labels.numel() for _, _, labels in produced), 8)


if __name__ == "__main__":
    unittest.main()

