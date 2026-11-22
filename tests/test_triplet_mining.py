"""复核半困难挖掘的候选范围、距离边界和随机回退。"""

import unittest

import torch

from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.task3.data import TripletDataset, TripletRecord
from omniglot_learning.task3.mining import mine_semi_hard_negatives


class SemiHardMiningTests(unittest.TestCase):
    """用已知平方距离的小规模候选池检查采样。"""

    def setUp(self) -> None:
        """构造含半困难、边界、异字母表和异书写编号候选的嵌入。"""
        drawers = (1, 2, 3)
        alphabets = {
            "a": {
                "anchor_class": {1: 10, 2: 20, 3: 30},
                "hard": {1: 11, 2: 21, 3: 31},
                "positive_boundary": {1: 12, 2: 22, 3: 32},
                "semi_hard_1": {1: 13, 2: 23, 3: 33},
                "semi_hard_2": {1: 14, 2: 24, 3: 34},
                "margin_boundary": {1: 15, 2: 25, 3: 35},
            },
            "b": {
                "other_class": {1: 16, 2: 26, 3: 36},
            },
        }
        self.split = Split("train", alphabets, {"a": drawers, "b": drawers})
        self.record = TripletRecord(anchor_index=10, positive_index=20, negative_index=21)
        self.margin = 3.0

        # 锚点在原点，正例的平方距离为 1，半困难区间为 (1, 4)。
        vectors = {}
        for characters in alphabets.values():
            for image_indices in characters.values():
                for image_index in image_indices.values():
                    vectors[image_index] = (3.0, 3.0)
        vectors[10] = (0.0, 0.0)
        vectors[20] = (1.0, 0.0)
        vectors[21] = (0.0, 0.0)
        vectors[22] = (0.0, 1.0)
        vectors[23] = (1.0, 1.0)
        vectors[24] = (-1.0, -1.0)
        vectors[25] = (2.0, 0.0)
        # 这些图也落在距离区间内，但不在合法候选组。
        vectors[11] = (1.0, 1.0)
        vectors[26] = (1.0, 1.0)
        vectors[30] = (1.0, 1.0)
        self.image_rows = {}
        embedding_rows = []
        # 缓存按图像索引降序排列，便于发现混用图像索引和缓存行号的问题。
        for row, image_index in enumerate(sorted(vectors, reverse=True)):
            self.image_rows[image_index] = row
            embedding_rows.append(vectors[image_index])
        self.embeddings = torch.tensor(embedding_rows, dtype=torch.float32)

    def test_replaces_only_requested_positions_with_valid_negatives(self) -> None:
        """尝试数向下取整，种子可复现，每条记录的锚点和正例保持对应。"""
        records = [self.record] * 7
        result = mine_semi_hard_negatives(
            self.split, records, self.embeddings, self.image_rows, self.margin, 0.5, seed=42,
        )
        repeated = mine_semi_hard_negatives(
            self.split, records, self.embeddings, self.image_rows, self.margin, 0.5, seed=42,
        )
        mined_records, attempts, matched = result
        self.assertEqual(result, repeated)
        self.assertEqual(attempts, 3)
        self.assertEqual(matched, 3)
        self.assertEqual(len(mined_records), len(records))
        changed = 0
        for original, mined in zip(records, mined_records, strict=True):
            self.assertEqual(original.negative_index, 21)
            self.assertEqual(mined.anchor_index, original.anchor_index)
            self.assertEqual(mined.positive_index, original.positive_index)
            if mined != original:
                changed += 1
                self.assertIn(mined.negative_index, (23, 24))
        self.assertEqual(changed, attempts)

    def test_excludes_interval_endpoints_and_falls_back(self) -> None:
        """边界样本和不符合规则的近邻均被排除，空候选保留原负例。"""
        embeddings = self.embeddings.clone()
        embeddings[self.image_rows[23]] = embeddings[self.image_rows[22]]
        embeddings[self.image_rows[24]] = embeddings[self.image_rows[25]]
        records = [self.record]
        mined_records, attempts, matched = mine_semi_hard_negatives(
            self.split, records, embeddings, self.image_rows, self.margin, 1.0, seed=42,
        )
        self.assertEqual(attempts, 1)
        self.assertEqual(matched, 0)
        self.assertEqual(mined_records, records)

    def test_existing_semi_hard_negative_can_count_as_a_match(self) -> None:
        """原负例也参与筛选，合格且被抽中时计入命中数。"""
        embeddings = self.embeddings.clone()
        embeddings[self.image_rows[24]] = embeddings[self.image_rows[25]]
        records = [TripletRecord(anchor_index=10, positive_index=20, negative_index=23)]
        mined_records, attempts, matched = mine_semi_hard_negatives(
            self.split, records, embeddings, self.image_rows, self.margin, 1.0, seed=42,
        )
        self.assertEqual(attempts, 1)
        self.assertEqual(matched, 1)
        self.assertEqual(mined_records, records)

    def test_rejects_validation_split(self) -> None:
        """挖掘入口拒绝从验证划分生成训练负例。"""
        validation = Split("validation", self.split.alphabets, self.split.drawers_by_alphabet)
        with self.assertRaises(ValueError):
            mine_semi_hard_negatives(
                validation, [self.record], self.embeddings, self.image_rows, self.margin, 1.0, seed=42,
            )

    def test_dataset_reads_preselected_records(self) -> None:
        """训练数据集通过预选索引读取负例的原始图像。"""
        images = torch.arange(37, dtype=torch.float32).view(-1, 1, 1, 1)
        corpus = Corpus(images, ())
        mined_records, _, _ = mine_semi_hard_negatives(
            self.split, [self.record], self.embeddings, self.image_rows, self.margin, 1.0, seed=42,
        )
        dataset = TripletDataset(corpus, self.split, count=1, seed=42, triplet_records=mined_records)
        anchor, positive, negative = dataset[0]
        self.assertEqual(len(dataset), 1)
        self.assertEqual(anchor.item(), 10)
        self.assertEqual(positive.item(), 20)
        self.assertEqual(negative.item(), mined_records[0].negative_index)


if __name__ == "__main__":
    unittest.main()
