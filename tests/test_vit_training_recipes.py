"""验证 ViT 附加方案的平移、逐轮学习率和检查点隔离。"""

from pathlib import Path
import unittest

import torch

from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.task4.data import ClassificationDataset
from omniglot_learning.task4.experiment import checkpoint_signature
from omniglot_learning.task_t.config import AdamWConfig, load_backbone_comparison_config
from omniglot_learning.task_t.training import TranslatedTrainingDataset, adamw_learning_rate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_PRESET = PROJECT_ROOT / "configs/task-t/transformer_conv_stem.toml"


class TranslationTests(unittest.TestCase):
    def test_translation_moves_ink_and_zero_fills_the_edge(self) -> None:
        """像素沿指定方向移动，移出边界的像素不会绕回图像。"""
        pixels = torch.zeros(1, 1, 28, 28)
        pixels[0, 0, 1, 1] = 0.5
        pixels[0, 0, 1, -1] = 1
        corpus = Corpus(pixels, ("example.png",))
        split = Split("train", {"Alphabet": {"character01": {1: 0}}}, {"Alphabet": (1,)})
        dataset = ClassificationDataset(corpus, split, ("Alphabet/character01",))
        expanded = TranslatedTrainingDataset(dataset, max_pixels=1, seed=42)
        expanded.offsets[0] = (1, -1)

        translated, target = expanded[0]
        expected = torch.zeros(1, 28, 28)
        expected[0, 0, 2] = 0.5
        torch.testing.assert_close(translated, expected)
        self.assertEqual(target, 0)
        self.assertEqual(len(expanded), len(dataset))
        self.assertEqual(pixels[0, 0, 1, -1].item(), 1)

    def test_offsets_repeat_with_the_same_seed(self) -> None:
        """增强随机性独立于 PyTorch 的全局状态及批次顺序。"""
        dataset = [None] * 32
        first = TranslatedTrainingDataset(dataset, max_pixels=1, seed=42)
        second = TranslatedTrainingDataset(dataset, max_pixels=1, seed=42)
        next_epoch = TranslatedTrainingDataset(dataset, max_pixels=1, seed=43)
        self.assertEqual(first.offsets, second.offsets)
        self.assertNotEqual(first.offsets, next_epoch.offsets)
        for dx, dy in first.offsets:
            self.assertLessEqual(abs(dx), 1)
            self.assertLessEqual(abs(dy), 1)


class TrainingRecipeTests(unittest.TestCase):
    def test_adamw_schedule_endpoints(self) -> None:
        """第五轮达到峰值，余弦衰减不会提前越过学习率下限。"""
        config = AdamWConfig()
        first_lr = adamw_learning_rate(config, 1, 200)
        peak_lr = adamw_learning_rate(config, 5, 200)
        after_peak_lr = adamw_learning_rate(config, 6, 200)
        final_lr = adamw_learning_rate(config, 200, 200)
        self.assertAlmostEqual(first_lr, 0.00006)
        self.assertAlmostEqual(peak_lr, config.learning_rate)
        self.assertLess(after_peak_lr, peak_lr)
        self.assertGreater(after_peak_lr, final_lr)
        self.assertAlmostEqual(final_lr, config.min_learning_rate)
        with self.assertRaises(ValueError):
            config.validate(max_epochs=5)

    def test_recipes_only_add_the_selected_change(self) -> None:
        """三个方案继承同一模型和 SGD 基线字段，分别写入自己的运行前缀。"""
        baseline = load_backbone_comparison_config(BASE_PRESET, PROJECT_ROOT)
        for recipe, field in (
            ("translation", "augmentation"), ("affine", "affine"), ("adamw", "optimizer"),
        ):
            with self.subTest(recipe=recipe):
                candidate = load_backbone_comparison_config(BASE_PRESET, PROJECT_ROOT, recipe=recipe)
                expected = baseline.snapshot()
                expected["run_dir"] = f"{baseline.run_dir}-{recipe}"
                self.assertEqual(set(candidate.recipe_settings()), {field})
                expected.update(candidate.recipe_settings())
                self.assertEqual(candidate.snapshot(), expected)
                self.assertEqual(candidate.training, baseline.training)
        self.assertEqual(baseline.recipe_settings(), {})

    def test_recipe_changes_the_checkpoint_signature(self) -> None:
        """已有 SGD 检查点签名保持一致，增强和 AdamW 归档会记录各自设置。"""
        from omniglot_learning.task_t.experiment import BackboneComparisonExperiment

        description = {"sha256": "same-data"}
        class_names = ("Alphabet/character01",)
        baseline = load_backbone_comparison_config(BASE_PRESET, PROJECT_ROOT)
        original = checkpoint_signature(baseline, description, class_names)
        experiment = BackboneComparisonExperiment(baseline)
        self.assertEqual(experiment._checkpoint_signature(description, class_names), original)
        for recipe in ("translation", "affine", "adamw"):
            with self.subTest(recipe=recipe):
                config = load_backbone_comparison_config(BASE_PRESET, PROJECT_ROOT, recipe=recipe)
                experiment = BackboneComparisonExperiment(config)
                signature = experiment._checkpoint_signature(description, class_names)
                expected = original.copy()
                expected.update(config.recipe_settings())
                self.assertEqual(signature, expected)
                self.assertNotEqual(signature, original)
