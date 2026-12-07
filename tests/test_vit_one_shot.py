"""核对任务 4 方式 1 的 Transformer 分类器接口。"""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from omniglot_learning.task_t.config import (
    AffineConfig,
    load_one_shot_transformer_config,
)
from omniglot_learning.task_t.model import UNSHUFFLE_81_ARCHITECTURE
from omniglot_learning.task_t.one_shot import OneShotTransformerExperiment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs/task-t/one-shot_vit81_unshuffle_affine.toml"


class OneShotTransformerConfigTests(unittest.TestCase):
    """方式 1 的 ViT 配置保持 one-shot 协议和干净的 CNN 接口。"""

    def test_config_uses_one_shot_protocol_and_affine(self) -> None:
        """配置记录 one-shot、81×81 ViT 与逐轮仿射。"""
        config = load_one_shot_transformer_config(CONFIG_PATH, PROJECT_ROOT)
        self.assertEqual(config.protocol, "one-shot")
        self.assertEqual(config.architecture, UNSHUFFLE_81_ARCHITECTURE)
        self.assertEqual(config.image_size, 81)
        self.assertEqual(config.embedding_dim, 128)
        self.assertEqual(config.feature_activation, "identity")
        self.assertIsInstance(config.affine, AffineConfig)
        self.assertEqual(config.snapshot()["protocol"], "one-shot")
        self.assertIn("affine", config.recipe_settings())

    def test_closed_set_protocol_is_rejected(self) -> None:
        """方式 2 的闭集配置不能误用该入口。"""
        text = CONFIG_PATH.read_text(encoding="utf-8").replace("one-shot", "closed-set")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_one_shot_transformer_config(path, PROJECT_ROOT)

    def test_cnn_architecture_is_rejected(self) -> None:
        """方式 1 的 CNN 对照应走原任务 4 入口。"""
        text = CONFIG_PATH.read_text(encoding="utf-8").replace(UNSHUFFLE_81_ARCHITECTURE, "paper81")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_one_shot_transformer_config(path, PROJECT_ROOT)

    def test_invalid_feature_activation_is_rejected(self) -> None:
        """最近邻读出方式只允许 ReLU 或恒等映射。"""
        text = CONFIG_PATH.read_text(encoding="utf-8").replace(
            'feature_activation = "identity"', 'feature_activation = "tanh"',
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_one_shot_transformer_config(path, PROJECT_ROOT)

    def test_affine_copies_are_rejected(self) -> None:
        """逐轮仿射与批量仿射副本不应混用。"""
        text = CONFIG_PATH.read_text(encoding="utf-8").replace(
            "\n[training]\n", "\naffine_copies = 8\n\n[training]\n",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_one_shot_transformer_config(path, PROJECT_ROOT)


class OneShotTransformerModelTests(unittest.TestCase):
    """分类器暴露任务 4 需要的 logits 和归一化特征两种接口。"""

    def setUp(self) -> None:
        """构造 CPU 上的小型 one-shot 实验，避免依赖 MPS。"""
        config = load_one_shot_transformer_config(CONFIG_PATH, PROJECT_ROOT)
        config = replace(config, device="cpu", run_dir=PROJECT_ROOT / ".tmp-vit-one-shot-test")
        self.config = config
        self.experiment = OneShotTransformerExperiment(config)

    def test_forward_and_encode_shapes(self) -> None:
        """分类头输出 964 类 logit，特征 L2 归一化后用于最近邻。"""
        model = self.experiment._build_model(964)
        model.eval()
        images = torch.rand(2, 1, 81, 81)
        with torch.no_grad():
            logits = model(images)
            embeddings = model.encode(images)
        self.assertEqual(tuple(logits.shape), (2, 964))
        self.assertEqual(tuple(embeddings.shape), (2, 128))
        norms = embeddings.norm(dim=1)
        torch.testing.assert_close(norms, torch.ones(2), rtol=1e-5, atol=1e-5)

    def test_identity_readout_skips_relu_for_nearest_neighbors(self) -> None:
        """恒等读出直接归一化骨干特征，供验证集选择更优的匹配口径。"""
        model = self.experiment._build_model(964)
        self.assertFalse(model.encode_activation)
        model.eval()
        images = torch.rand(2, 1, 81, 81)
        with torch.no_grad():
            identity_embeddings = model.encode(images)
            model.encode_activation = True
            relu_embeddings = model.encode(images)
        self.assertFalse(torch.allclose(identity_embeddings, relu_embeddings))
        torch.testing.assert_close(identity_embeddings.norm(dim=1), torch.ones(2), rtol=1e-5, atol=1e-5)

    def test_parameter_count_matches_memory_budget(self) -> None:
        """1M 级参数便于在 32 GB 统一内存的 M5 上完整训练。"""
        model = self.experiment._build_model(964)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(parameters, 1_000_000)
        self.assertLess(parameters, 1_500_000)

    def test_checkpoint_signature_records_recipe_and_protocol(self) -> None:
        """实验签名保留 one-shot 协议，并记录仿射方案。"""
        signature = self.experiment._checkpoint_signature({"sha256": "fixture"}, ("Alphabet/character",))
        self.assertEqual(signature["protocol"], "one-shot")
        self.assertEqual(signature["architecture"], UNSHUFFLE_81_ARCHITECTURE)
        self.assertIn("affine", signature)


if __name__ == "__main__":
    unittest.main()
