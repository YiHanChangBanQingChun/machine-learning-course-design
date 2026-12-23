"""核对 ViT 验证对照只允许改变声明的一项设置。"""

import json
from pathlib import Path
import tempfile
import unittest

from omniglot_learning.task_t.comparison import compare_validation


class ViTComparisonTests(unittest.TestCase):
    """通过临时验证归档覆盖旧版和新增训练方案。"""

    def setUp(self) -> None:
        """给各测试提供独立归档目录。"""
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.archive_root = Path(temporary_directory.name)

    def _archive(
        self, name: str, architecture: str, *, epoch_correct: tuple[int, ...] = (3246,), **config_changes,
    ) -> Path:
        """构造闭集验证日志及该日志中最佳轮次的摘要。"""
        run_dir = self.archive_root / name
        run_dir.mkdir()
        best_correct = max(epoch_correct)
        best_epoch = epoch_correct.index(best_correct) + 1
        config = {
            "protocol": "closed-set",
            "architecture": architecture,
            "embedding_dim": 128,
            "seed": 42,
            "threads": 6,
            "amp": False,
            "training": {"batch_size": 128},
        }
        config.update(config_changes)
        records = {
            "config": config,
            "split": {
                "image_shape": [1, 28, 28],
                "sha256": "study-split",
                "splits": {"train": {"character_count": 1623}},
            },
            "environment": {
                "device": "cpu",
                "torch_version": "2.8.0",
                "training_precision": "fp32",
                "parameter_count": 1000000,
            },
            "validation": {
                "protocol": "closed-set",
                "best_epoch": best_epoch,
                "accuracy": best_correct / 6492,
                "correct": best_correct,
                "trial_count": 6492,
                "cross_entropy": 1.2,
            },
        }
        for filename, record in records.items():
            path = run_dir / f"{filename}.json"
            path.write_text(json.dumps(record), encoding="utf-8")
        history_path = run_dir / "history.csv"
        history_lines = ["epoch,validation_accuracy,seconds\n"]
        for epoch, correct in enumerate(epoch_correct, start=1):
            accuracy = correct / 6492
            history_lines.append(f"{epoch},{accuracy},2.0\n")
        history_path.write_text("".join(history_lines), encoding="utf-8")
        return run_dir

    def test_structure_comparison_accepts_conv_baseline(self) -> None:
        """结构对照可使用已完成的卷积模型作基线。"""
        baseline = self._archive("baseline", "vit28_conv_stem")
        candidate = self._archive("candidate", "vit28_mean_pool")
        result = compare_validation(baseline, candidate)
        self.assertEqual(result["baseline"]["architecture"], "vit28_conv_stem")
        self.assertEqual(result["correct_difference"], 0)

    def test_training_comparison_requires_declared_change(self) -> None:
        """具备新增方案字段的归档可以与默认 SGD、无增强归档对照。"""
        baseline = self._archive("baseline", "vit28_conv_stem")
        translation = self._archive(
            "translation", "vit28_conv_stem", augmentation={"max_translation_pixels": 1},
        )
        adamw = self._archive("adamw", "vit28_conv_stem", optimizer={"name": "adamw"})
        compare_validation(baseline, translation, change="translation")
        compare_validation(baseline, adamw, change="optimizer")

        with self.assertRaisesRegex(ValueError, "augmentation"):
            compare_validation(baseline, translation)
        with self.assertRaisesRegex(ValueError, "没有发生"):
            compare_validation(baseline, baseline, change="translation")

    def test_training_comparison_rejects_other_changes(self) -> None:
        """优化方案的例外只覆盖优化方案字段。"""
        baseline = self._archive("baseline", "vit28_conv_stem")
        wrong_model = self._archive("wrong_model", "vit28", optimizer={"name": "adamw"})
        wrong_seed = self._archive("wrong_seed", "vit28_conv_stem", optimizer={"name": "adamw"}, seed=43)
        mixed = self._archive(
            "mixed", "vit28_conv_stem", optimizer={"name": "adamw"}, augmentation={"max_translation_pixels": 1},
        )
        with self.assertRaisesRegex(ValueError, "架构"):
            compare_validation(baseline, wrong_model, change="optimizer")
        with self.assertRaisesRegex(ValueError, "seed"):
            compare_validation(baseline, wrong_seed, change="optimizer")
        with self.assertRaisesRegex(ValueError, "augmentation"):
            compare_validation(baseline, mixed, change="optimizer")
        with self.assertRaisesRegex(ValueError, "optimizer"):
            compare_validation(baseline, mixed, change="translation")

    def test_training_budget_reports_best_validation_at_common_epochs(self) -> None:
        """同时比较完整归档和共同轮次，同分时选最早一轮。"""
        architecture = "vit28_conv_mean_pool"
        baseline = self._archive(
            "baseline", architecture, epoch_correct=(3100, 3300, 3300),
            training={"batch_size": 128, "max_epochs": 3}, augmentation={"max_translation_pixels": 1},
        )
        candidate = self._archive(
            "candidate", architecture, epoch_correct=(3100, 3300, 3300, 3400),
            training={"batch_size": 128, "max_epochs": 5}, augmentation={"max_translation_pixels": 1},
        )
        result = compare_validation(baseline, candidate, change="training_budget")
        self.assertEqual(result["correct_difference"], 100)
        budget = result["training_budget"]
        self.assertEqual(budget["baseline_max_epochs"], 3)
        self.assertEqual(budget["candidate_max_epochs"], 5)
        self.assertEqual(budget["common_completed_epochs"], 3)
        expected = {"best_epoch": 2, "correct": 3300, "accuracy": 3300 / 6492}
        self.assertEqual(budget["baseline_at_common_epochs"], expected)
        self.assertEqual(budget["candidate_at_common_epochs"], expected)
        with self.assertRaisesRegex(ValueError, "training"):
            compare_validation(baseline, candidate)

    def test_training_budget_rejects_changes_outside_max_epochs(self) -> None:
        """轮次预算对照仍然核对架构、种子、增强及其他训练参数。"""
        architecture = "vit28_conv_mean_pool"
        baseline = self._archive("baseline", architecture, training={"batch_size": 128, "max_epochs": 200})
        wrong_batch = self._archive("wrong_batch", architecture, training={"batch_size": 64, "max_epochs": 300})
        longer_training = {"batch_size": 128, "max_epochs": 300}
        wrong_seed = self._archive("wrong_seed", architecture, training=longer_training, seed=43)
        wrong_model = self._archive("wrong_model", "vit28", training=longer_training)
        augmented = self._archive(
            "augmented", architecture, training=longer_training, augmentation={"max_translation_pixels": 1},
        )
        with self.assertRaisesRegex(ValueError, "max_epochs"):
            compare_validation(baseline, wrong_batch, change="training_budget")
        with self.assertRaisesRegex(ValueError, "seed"):
            compare_validation(baseline, wrong_seed, change="training_budget")
        with self.assertRaisesRegex(ValueError, "架构"):
            compare_validation(baseline, wrong_model, change="training_budget")
        with self.assertRaisesRegex(ValueError, "augmentation"):
            compare_validation(baseline, augmented, change="training_budget")
        with self.assertRaisesRegex(ValueError, "没有发生"):
            compare_validation(baseline, baseline, change="training_budget")

    def test_training_budget_rejects_adamw_schedule(self) -> None:
        """余弦衰减以轮次上限为周期，区分该情况与原 SGD。"""
        architecture = "vit28_conv_mean_pool"
        adamw = {"name": "adamw"}
        baseline = self._archive("baseline", architecture, training={"max_epochs": 200}, optimizer=adamw)
        candidate = self._archive("candidate", architecture, training={"max_epochs": 300}, optimizer=adamw)
        with self.assertRaisesRegex(ValueError, "AdamW"):
            compare_validation(baseline, candidate, change="training_budget")
