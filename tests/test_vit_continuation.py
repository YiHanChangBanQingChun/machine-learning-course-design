"""核对延长 SGD 训练时的归档隔离与逐轮复现。"""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.task_cnn.config import load_backbone_comparison_config
from omniglot_learning.task_cnn.experiment import BackboneComparisonExperiment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRESET_PATH = PROJECT_ROOT / "configs/task-cnn/transformer_conv_mean_pool.toml"


class ViTContinuationTests(unittest.TestCase):
    def test_extension_matches_uninterrupted_sgd_and_preserves_source(self) -> None:
        """以小型闭集数据比较不中断训练和延长预算，并检查来源归档。"""
        generator = torch.Generator().manual_seed(17)
        images = torch.rand(8, 1, 28, 28, generator=generator)
        image_paths = tuple(f"glyph{index}.png" for index in range(len(images)))
        corpus = Corpus(images, image_paths)
        train = Split("train", {"A": {"a": {1: 0, 2: 1}, "b": {1: 2, 2: 3}}}, {"A": (1, 2)})
        validation = Split("validation", {"A": {"a": {3: 4}, "b": {3: 5}}}, {"A": (3,)})
        test = Split("test", {"A": {"a": {4: 6}, "b": {4: 7}}}, {"A": (4,)})
        data = (corpus, train, validation, test)

        base = load_backbone_comparison_config(PRESET_PATH, PROJECT_ROOT, recipe="translation")
        short_training = replace(base.training, max_epochs=2, batch_size=2)
        long_training = replace(short_training, max_epochs=4)
        with TemporaryDirectory() as temporary_directory:
            parent = Path(temporary_directory)
            source = replace(base, run_dir=parent / "source", training=short_training, device="cpu", threads=1)
            extended = replace(source, run_dir=parent / "extended", training=long_training)
            continuous = replace(extended, run_dir=parent / "continuous")
            with (
                patch("omniglot_learning.task4.experiment.load_classification_data", return_value=data),
                redirect_stdout(StringIO()),
            ):
                BackboneComparisonExperiment(source).train()
                source_checkpoint = source.run_dir / "checkpoint.pt"
                original_bytes = source_checkpoint.read_bytes()
                BackboneComparisonExperiment(extended).extend_training(source.run_dir)
                BackboneComparisonExperiment(continuous).train()
                metrics = BackboneComparisonExperiment(extended).evaluate()

            self.assertEqual(source_checkpoint.read_bytes(), original_bytes)
            self.assertFalse((source.run_dir / "metrics.json").exists())
            self.assertEqual(metrics["completed_epochs"], 4)
            continuation_path = extended.run_dir / "continuation.json"
            continuation = json.loads(continuation_path.read_text(encoding="utf-8"))
            self.assertEqual(continuation["source_run"], str(source.run_dir))
            self.assertEqual(continuation["source_completed_epochs"], 2)
            self.assertEqual(continuation["target_max_epochs"], 4)

            original_state = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
            extended_checkpoint = extended.run_dir / "checkpoint.pt"
            extended_state = torch.load(extended_checkpoint, map_location="cpu", weights_only=True)
            continuous_checkpoint = continuous.run_dir / "checkpoint.pt"
            continuous_state = torch.load(continuous_checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(extended_state["history"][:2], original_state["history"])
            self.assertEqual(extended_state["best_validation"], continuous_state["best_validation"])
            for name, weights in continuous_state["model"].items():
                torch.testing.assert_close(extended_state["model"][name], weights, rtol=0, atol=0)

            invalid_training = replace(long_training, weight_decay=0.001)
            invalid = replace(extended, run_dir=parent / "invalid", training=invalid_training)
            with self.assertRaisesRegex(ValueError, "只有 training.max_epochs"):
                BackboneComparisonExperiment(invalid).extend_training(source.run_dir)
            self.assertFalse((invalid.run_dir / "checkpoint.pt").exists())
