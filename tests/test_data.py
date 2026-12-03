"""使用本地 Omniglot 图像验证数据划分、样本配对和评测协议。"""

from collections import Counter
from pathlib import Path
import unittest

import torch

from omniglot_learning.common.config import TrainingConfig
from omniglot_learning.common.data import TEST_ALPHABETS, build_episodes, load_data
from omniglot_learning.common.pairs import PairDataset
from omniglot_learning.common.runtime import make_loader
from omniglot_learning.task1.batches import BatchedTrainingPairs


ROOT = Path(__file__).resolve().parents[1] / "data"


@unittest.skipUnless((ROOT / "omniglot-py" / "images_background").exists(), "本地 Omniglot 未解压")
class OmniglotProtocolTests(unittest.TestCase):
    """检查课程划分、增强复现性和 Lake 固定测试清单。"""

    @classmethod
    def setUpClass(cls) -> None:
        """加载一次真实图像及三个划分，由本测试类的用例共享。"""
        cls.corpus, cls.train, cls.validation, cls.test = load_data(ROOT)

    def test_partitions_and_preprocessing(self) -> None:
        """验证三份划分互不重叠，图像数量、形状和像素范围符合约定。"""
        splits = (self.train, self.validation, self.test)
        observed_counts = []
        observed_alphabets = set()
        observed_indices = set()
        for split in splits:
            self.assertFalse(observed_alphabets.intersection(split.alphabets))
            observed_alphabets.update(split.alphabets)
            image_count = 0
            for alphabet_name, alphabet in split.alphabets.items():
                selected_drawers = set(split.drawers_by_alphabet[alphabet_name])
                for character in alphabet.values():
                    self.assertEqual(set(character), selected_drawers)
                    for image_index in character.values():
                        self.assertNotIn(image_index, observed_indices)
                        observed_indices.add(image_index)
                        image_count += 1
            observed_counts.append((len(split.alphabets), image_count))

        self.assertEqual(observed_counts, [(30, 11568), (10, 1108), (10, 1528)])
        self.assertEqual(set(self.test.alphabets), set(TEST_ALPHABETS))
        self.assertEqual(self.corpus.images.shape, (14204, 1, 28, 28))
        self.assertEqual(self.corpus.images.dtype, torch.float32)
        self.assertGreaterEqual(self.corpus.images.min().item(), 0.0)
        self.assertLessEqual(self.corpus.images.max().item(), 1.0)

    def test_balanced_pairs_and_affine_reproducibility(self) -> None:
        """检查正负配对与字母表的均衡性，以及重复读取增强副本时的确定性。"""
        pairs = PairDataset(self.corpus, self.train, count=120, seed=42, affine_copies=8)
        self.assertEqual(len(pairs), 1080)
        counts = Counter()
        for pair in pairs.pair_records:
            image_1 = Path(self.corpus.relative_paths[pair.image_index_1])
            image_2 = Path(self.corpus.relative_paths[pair.image_index_2])
            self.assertEqual(image_1.parts[1], image_2.parts[1])
            self.assertNotEqual(image_1, image_2)
            self.assertEqual(image_1.parent == image_2.parent, bool(pair.label))
            counts[image_1.parts[1], pair.label] += 1
        self.assertEqual(len(counts), 60)
        self.assertEqual(set(counts.values()), {2})
        first_copy = pairs[120]
        same_copy = pairs[120]
        for actual, expected in zip(first_copy, same_copy, strict=True):
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(pairs.labels.sum().item(), 540.0)
        original_labels = pairs.labels[:120]
        for copy_number in range(1, 9):
            start = 120 * copy_number
            copy_labels = pairs.labels[start:start + 120]
            torch.testing.assert_close(copy_labels, original_labels)

    def test_batched_pairs_match_scalar_order_and_augmentation(self) -> None:
        """逐对路径和批量路径共享同一轮样本顺序、标签与仿射种子。"""
        settings = TrainingConfig(batch_size=37)
        for affine_copies in (0, 8):
            with self.subTest(affine_copies=affine_copies):
                pairs = PairDataset(self.corpus, self.train, 60, 42, affine_copies, matched_pairs=True)
                reference = make_loader(pairs, settings, 51, shuffle=True)
                loader = BatchedTrainingPairs(pairs, torch.device("cpu"))
                batches = loader.batches(settings, 51)
                for expected, actual in zip(reference, batches, strict=True):
                    for expected_image, actual_image in zip(expected[:2], actual[:2], strict=True):
                        torch.testing.assert_close(actual_image, expected_image, rtol=1e-5, atol=3e-6)
                    self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_matched_pairs_balance_anchors_and_ordered_drawer_slots(self) -> None:
        """同一个锚图和候选编号所产生的正对、负对数量相同。"""
        for split, count in ((self.train, 600), (self.validation, 200), (self.test, 200)):
            with self.subTest(split=split.name):
                pairs = PairDataset(self.corpus, split, count, seed=42, matched_pairs=True)
                repeated = PairDataset(self.corpus, split, count, seed=42, matched_pairs=True)
                self.assertEqual(pairs.pair_records, repeated.pair_records)
                counts = Counter()
                positive_groups = Counter()
                negative_groups = Counter()
                for pair in pairs.pair_records:
                    anchor = Path(self.corpus.relative_paths[pair.image_index_1])
                    candidate = Path(self.corpus.relative_paths[pair.image_index_2])
                    anchor_drawer = anchor.stem.rsplit("_", 1)[1]
                    candidate_drawer = candidate.stem.rsplit("_", 1)[1]
                    self.assertNotEqual(anchor_drawer, candidate_drawer)
                    self.assertEqual(anchor.parent.parent, candidate.parent.parent)
                    self.assertEqual(anchor.parent == candidate.parent, bool(pair.label))
                    counts[anchor.parts[1], pair.label] += 1
                    group_key = (pair.image_index_1, candidate_drawer)
                    if pair.label == 1:
                        positive_groups[group_key] += 1
                    else:
                        negative_groups[group_key] += 1
                self.assertEqual(len(counts), 2 * len(split.alphabets))
                self.assertEqual(set(counts.values()), {10})
                self.assertEqual(positive_groups, negative_groups)

    def test_cross_drawer_training_replaces_only_matching_negative_drawers(self) -> None:
        """只替换同编号负对的第二张图，保持其它图像和成对标签的顺序。"""
        base = PairDataset(self.corpus, self.train, count=600, seed=42)
        changed = PairDataset(self.corpus, self.train, count=600, seed=42, cross_drawer_negatives=True)
        replacements = 0
        for original, candidate in zip(base.pair_records, changed.pair_records, strict=True):
            self.assertEqual(original.label, candidate.label)
            self.assertEqual(original.image_index_1, candidate.image_index_1)
            first = Path(self.corpus.relative_paths[original.image_index_1])
            second = Path(self.corpus.relative_paths[original.image_index_2])
            candidate_second = Path(self.corpus.relative_paths[candidate.image_index_2])
            first_drawer = first.stem.rsplit("_", 1)[1]
            second_drawer = second.stem.rsplit("_", 1)[1]
            candidate_drawer = candidate_second.stem.rsplit("_", 1)[1]
            if original.label == 0 and first_drawer == second_drawer:
                self.assertEqual(second.parent, candidate_second.parent)
                self.assertNotEqual(first_drawer, candidate_drawer)
                replacements += 1
            else:
                self.assertEqual(original, candidate)
        self.assertGreater(replacements, 0)
        with self.assertRaisesRegex(ValueError, "只能用于训练集"):
            PairDataset(self.corpus, self.validation, count=600, seed=43, cross_drawer_negatives=True)

    def test_official_task_matches_query_to_candidate(self) -> None:
        """核对官方查询的正确候选与书写编号，并确保测试清单独立于随机种子。"""
        test_episodes = build_episodes(self.test, rounds=20, seed=17)
        self.assertEqual(test_episodes, build_episodes(self.test, rounds=20, seed=99))
        self.assertEqual(test_episodes[0].run, "run01")
        self.assertEqual(test_episodes[0].query_drawer, 8)
        self.assertEqual(test_episodes[0].support_drawer, 5)
        self.assertEqual(test_episodes[0].target_indices[0], 7)
        test_drawers = {}
        for episode in test_episodes:
            used_drawers = test_drawers.setdefault(episode.alphabet, set())
            self.assertNotIn(episode.query_drawer, used_drawers)
            self.assertNotIn(episode.support_drawer, used_drawers)
            used_drawers.update((episode.query_drawer, episode.support_drawer))
            self.assertEqual(len(episode.query_indices), 20)
            self.assertEqual(len(episode.support_indices), 20)
            for class_name, target in zip(episode.class_names, episode.target_indices, strict=True):
                self.assertEqual(class_name, episode.support_class_names[target])
        self.assertEqual(set(test_drawers), set(TEST_ALPHABETS))
        self.assertEqual({len(drawers) for drawers in test_drawers.values()}, {4})

    def test_validation_trials_cover_each_validation_alphabet(self) -> None:
        """验证固定种子的 16 组验证任务覆盖全部验证字母表。"""
        episodes = build_episodes(self.validation, rounds=16, seed=42)
        self.assertEqual(episodes, build_episodes(self.validation, rounds=16, seed=42))
        self.assertEqual(len(episodes), 16)
        self.assertEqual({episode.alphabet for episode in episodes}, set(self.validation.alphabets))
        for episode in episodes:
            self.assertEqual(len(episode.class_names), 20)
            self.assertEqual(episode.class_names, episode.support_class_names)
            self.assertEqual(episode.target_indices, tuple(range(20)))
            self.assertNotEqual(episode.query_drawer, episode.support_drawer)

    def test_random_validation_alphabets_do_not_force_coverage(self) -> None:
        """验证每组独立选择字母表，同种子重复得到同一套 320 题。"""
        episodes = build_episodes(self.validation, rounds=16, seed=44, random_alphabets=True)
        repeated = build_episodes(self.validation, rounds=16, seed=44, random_alphabets=True)
        self.assertEqual(episodes, repeated)
        self.assertEqual(len(episodes), 16)
        first_round = build_episodes(self.validation, rounds=1, seed=44, random_alphabets=True)
        self.assertEqual(first_round, episodes[:1])
        for episode in episodes:
            self.assertEqual(len(set(episode.class_names)), 20)
            self.assertNotEqual(episode.query_drawer, episode.support_drawer)


if __name__ == "__main__":
    unittest.main()
