"""验证任务 3 的采样配置能与历史检查点兼容。"""

from dataclasses import replace
from pathlib import Path
import tomllib
import unittest

from omniglot_learning.task3.config import TripletTrainingConfig, load_triplet_config
from omniglot_learning.task3.experiment import checkpoint_signature


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TripletConfigTests(unittest.TestCase):
    """检查不同采样策略的配置归档和检查点签名。"""

    def test_default_sampling_preserves_the_legacy_signature(self) -> None:
        """训练字段保持旧归档的形式，固定随机检查点仍可以使用。"""
        path = PROJECT_ROOT / "configs" / "task3" / "course.toml"
        with path.open("rb") as stream:
            legacy_training = tomllib.load(stream)["training"]
        config = load_triplet_config(path, PROJECT_ROOT)
        signature = checkpoint_signature(config, {"sha256": "fixture"})

        self.assertEqual(config.training.sampling, "fixed_random")
        self.assertEqual(signature["protocol_version"], 1)
        self.assertEqual(signature["training"], legacy_training)
        self.assertEqual(config.snapshot()["training"], legacy_training)

    def test_dynamic_sampling_records_active_settings(self) -> None:
        """四份对照配置各用独立前缀，半困难设置改变检查点签名。"""
        config_dir = PROJECT_ROOT / "script" / "script-cfg"
        run_directories = set()
        for seed in (42, 43):
            for sampling in ("epoch_random", "semi_hard"):
                with self.subTest(seed=seed, sampling=sampling):
                    filename = f"task3_course_seed{seed}_{sampling}.toml"
                    config = load_triplet_config(config_dir / filename, PROJECT_ROOT)
                    self.assertEqual(config.seed, seed)
                    self.assertEqual(config.margin, 0.5)
                    self.assertNotIn(config.run_dir, run_directories)
                    run_directories.add(config.run_dir)

                    signature = checkpoint_signature(config, {"sha256": "fixture"})
                    training = signature["training"]
                    self.assertEqual(training["sampling"], sampling)
                    self.assertEqual(config.snapshot()["training"], training)
                    if sampling == "epoch_random":
                        self.assertNotIn("mining_warmup_epochs", training)
                        self.assertNotIn("mining_fraction", training)
                    else:
                        self.assertEqual(training["mining_warmup_epochs"], 5)
                        self.assertEqual(training["mining_fraction"], 0.5)
                        new_training = replace(config.training, mining_fraction=0.25)
                        new_config = replace(config, training=new_training)
                        new_signature = checkpoint_signature(new_config, {"sha256": "fixture"})
                        self.assertNotEqual(new_signature, signature)

    def test_mining_allows_affine_copies_with_original_image_screening(self) -> None:
        """半困难筛选按原始训练图距离进行，仿射副本仍可附加在选中三元组上。"""
        training = TripletTrainingConfig(sampling="semi_hard", affine_copies=8)
        training.validate()

    def test_mining_stop_epoch_requires_a_valid_window(self) -> None:
        """停止轮次必须晚于热身轮次，且只在半困难组进入归档。"""
        training = TripletTrainingConfig(
            sampling="semi_hard", mining_warmup_epochs=5, mining_stop_epoch=5,
        )
        with self.assertRaisesRegex(ValueError, "mining_stop_epoch"):
            training.validate()
        windowed = TripletTrainingConfig(
            sampling="semi_hard", mining_warmup_epochs=1, mining_stop_epoch=20,
        )
        windowed.validate()
        self.assertEqual(windowed.checkpoint_settings()["mining_stop_epoch"], 20)
        default = TripletTrainingConfig(sampling="semi_hard")
        self.assertNotIn("mining_stop_epoch", default.checkpoint_settings())
        random_sampling = TripletTrainingConfig(sampling="epoch_random", mining_stop_epoch=20)
        self.assertNotIn("mining_stop_epoch", random_sampling.checkpoint_settings())
