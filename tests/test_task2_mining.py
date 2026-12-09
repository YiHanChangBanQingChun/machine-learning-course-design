"""复核任务 2 半困难负例挖掘的候选范围和配置签名。"""

from dataclasses import replace
from pathlib import Path
import unittest

import torch

from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.common.pairs import PairDataset, PairRecord
from omniglot_learning.task2.config import load_contrastive_config
from omniglot_learning.task2.experiment import checkpoint_signature
from omniglot_learning.task2.mining import mine_semi_hard_negative_pairs

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PairMiningTests(unittest.TestCase):
    """用已知欧氏距离的小规模候选池检查异类对挖掘。"""

    def setUp(self) -> None:
        """构造含半困难、边界和异字母表候选的嵌入。"""
        drawers = (1, 2, 3)
        alphabets = {
            "a": {
                "anchor_class": {1: 10, 2: 20, 3: 30},
                "hard": {1: 11, 2: 21, 3: 31},
                "semi_hard_1": {1: 13, 2: 23, 3: 33},
                "semi_hard_2": {1: 14, 2: 24, 3: 34},
                "margin_boundary": {1: 15, 2: 25, 3: 35},
            },
            "b": {
                "other_class": {1: 16, 2: 26, 3: 36},
            },
        }
        self.split = Split("train", alphabets, {"a": drawers, "b": drawers})
        self.record = PairRecord(image_index_1=10, image_index_2=21, label=0)
        self.margin = 2.0

        vectors = {}
        for characters in alphabets.values():
            for image_indices in characters.values():
                for image_index in image_indices.values():
                    vectors[image_index] = (3.0, 3.0)
        vectors[10] = (0.0, 0.0)
        vectors[21] = (0.0, 0.0)
        vectors[23] = (1.0, 1.0)
        vectors[24] = (-1.0, -1.0)
        vectors[25] = (2.0, 0.0)
        vectors[11] = (1.0, 1.0)
        vectors[26] = (1.0, 1.0)
        self.image_rows = {}
        embedding_rows = []
        for row, image_index in enumerate(sorted(vectors, reverse=True)):
            self.image_rows[image_index] = row
            embedding_rows.append(vectors[image_index])
        self.embeddings = torch.tensor(embedding_rows, dtype=torch.float32)

    def test_replaces_only_negative_pairs_inside_margin(self) -> None:
        """尝试数按异类对比例向下取整，种子可复现，第一张图和标签保持不变。"""
        records = [self.record] * 7 + [PairRecord(20, 21, 1)]
        result = mine_semi_hard_negative_pairs(
            self.split, records, self.embeddings, self.image_rows, self.margin, 0.5, seed=42,
        )
        repeated = mine_semi_hard_negative_pairs(
            self.split, records, self.embeddings, self.image_rows, self.margin, 0.5, seed=42,
        )
        mined_records, attempts, matched = result
        self.assertEqual(result, repeated)
        self.assertEqual(attempts, 3)
        self.assertGreater(matched, 0)
        self.assertEqual(len(mined_records), len(records))
        self.assertEqual(mined_records[-1], records[-1])
        for mined in mined_records[:-1]:
            self.assertEqual(mined.image_index_1, 10)
            self.assertEqual(mined.label, 0)
            self.assertNotEqual(mined.image_index_2, 10)


    def test_matched_active_preserves_drawer_and_excludes_anchor_character(self) -> None:
        """即使锚字符的另一写法距离为零，也只能从原负例编号的异类中选取。"""
        self.embeddings[self.image_rows[20]] = self.embeddings[self.image_rows[10]]
        records = [self.record] * 100
        result, attempted, matched = mine_semi_hard_negative_pairs(
            self.split, records, self.embeddings, self.image_rows, self.margin, 1.0,
            seed=42, preserve_drawer=True,
        )
        self.assertEqual((attempted, matched), (100, 100))
        selected = {record.image_index_2 for record in result}
        self.assertEqual(selected, {21, 23, 24})


class PairMiningConfigTests(unittest.TestCase):
    """检查半困难配置的归档字段和检查点签名。"""

    def test_default_mining_preserves_legacy_signature(self) -> None:
        """默认不挖掘时，旧检查点签名不含挖掘字段。"""
        base = load_contrastive_config(PROJECT_ROOT / "configs/task2/course.toml", PROJECT_ROOT)
        signature = checkpoint_signature(base, {"sha256": "fixture"})
        self.assertNotIn("pair_mining", signature)
        self.assertNotIn("mining_fraction", signature)

    def test_semi_hard_settings_change_signature(self) -> None:
        """启用半困难后，热身轮数和挖掘比例进入签名。"""
        base = load_contrastive_config(PROJECT_ROOT / "configs/task2/course.toml", PROJECT_ROOT)
        variant = replace(
            base,
            pair_mining="semi_hard",
            mining_warmup_epochs=1,
            mining_fraction=0.5,
        )
        signature = checkpoint_signature(variant, {"sha256": "fixture"})
        self.assertEqual(signature["pair_mining"], "semi_hard")
        self.assertEqual(signature["mining_warmup_epochs"], 1)
        self.assertEqual(signature["mining_fraction"], 0.5)
        self.assertNotIn("mining_stop_epoch", signature)
        windowed = replace(variant, mining_stop_epoch=20)
        window_signature = checkpoint_signature(windowed, {"sha256": "fixture"})
        self.assertEqual(window_signature["mining_stop_epoch"], 20)

    def test_pair_dataset_accepts_prebuilt_records(self) -> None:
        """预生成配对可直接注入，长度必须与基础对数一致。"""
        drawers = (1, 2)
        alphabets = {"a": {"c1": {1: 0, 2: 1}, "c2": {1: 2, 2: 3}}}
        split = Split("train", alphabets, {"a": drawers})
        images = torch.zeros(4, 1, 2, 2)
        corpus = Corpus(images, ("0", "1", "2", "3"))
        records = [PairRecord(0, 2, 1), PairRecord(0, 3, 0)]
        pairs = PairDataset(corpus, split, 2, seed=1, pair_records=records)
        self.assertEqual(pairs.pair_records, records)
        with self.assertRaises(ValueError):
            PairDataset(corpus, split, 4, seed=1, pair_records=records)
