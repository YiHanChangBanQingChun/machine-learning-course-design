"""核对任务 2、3 的 Transformer 骨干接口。"""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from omniglot_learning.task2.config import load_contrastive_config
from omniglot_learning.task2.experiment import checkpoint_signature as contrastive_signature
from omniglot_learning.task2.model import ContrastiveSiamese
from omniglot_learning.task3.config import load_triplet_config
from omniglot_learning.task3.experiment import checkpoint_signature as triplet_signature
from omniglot_learning.task3.model import TripletNetwork
from omniglot_learning.task_t.model import UNSHUFFLE_81_ARCHITECTURE


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ContrastiveTransformerTests(unittest.TestCase):
    """任务 2 的 ViT 组保持对比损失、最近邻与旧配置兼容。"""

    def test_vit_config_and_signature(self) -> None:
        """ViT 配置读取 81×81 输入，并在签名中保留骨干名称。"""
        config = load_contrastive_config(PROJECT_ROOT / "configs/task2/vit81_affine.toml", PROJECT_ROOT)
        self.assertEqual(config.architecture, UNSHUFFLE_81_ARCHITECTURE)
        self.assertEqual(config.image_size, 81)
        self.assertEqual(config.embedding_dim, 128)
        self.assertEqual(config.margin, 1.5)
        self.assertEqual(config.validation_interval_batches, 500)
        signature = contrastive_signature(config, {"sha256": "fixture"})
        self.assertEqual(signature["architecture"], UNSHUFFLE_81_ARCHITECTURE)

    def test_vit_model_forward_and_encode(self) -> None:
        """共享 ViT 对输出成对距离，编码仍为单位归一化特征。"""
        model = ContrastiveSiamese(128, architecture=UNSHUFFLE_81_ARCHITECTURE).eval()
        x1 = torch.rand(2, 1, 81, 81)
        x2 = torch.rand(2, 1, 81, 81)
        with torch.inference_mode():
            distances = model(x1, x2)
            embeddings = model.encode(x1)
        self.assertEqual(tuple(distances.shape), (2,))
        self.assertEqual(tuple(embeddings.shape), (2, 128))
        torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(2), rtol=1e-5, atol=1e-5)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(parameters, 894_848)

    def test_vit_rejects_other_embedding_dim(self) -> None:
        """ViT 编码器固定输出 128 维，其他宽度在配置阶段拒绝。"""
        text = (PROJECT_ROOT / "configs/task2/vit81_affine.toml").read_text(encoding="utf-8")
        text = text.replace("embedding_dim = 128", "embedding_dim = 256")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_contrastive_config(path, PROJECT_ROOT)

    def test_legacy_cnn_snapshot_is_unchanged(self) -> None:
        """旧 CNN 配置的快照不出现 ViT 选项，检查点签名继续兼容。"""
        config = load_contrastive_config(PROJECT_ROOT / "configs/task2/paper81_affine.toml", PROJECT_ROOT)
        self.assertEqual(config.image_size, 81)
        self.assertNotIn("pair_sampling", config.snapshot())


class TripletTransformerTests(unittest.TestCase):
    """任务 3 的 ViT 组复用三元组训练和最近邻测试。"""

    def test_vit_config_and_signature(self) -> None:
        """ViT 三元组配置读取 81×81 输入，并记录轮内验证间隔。"""
        config = load_triplet_config(PROJECT_ROOT / "configs/task3/vit81_affine.toml", PROJECT_ROOT)
        self.assertEqual(config.architecture, UNSHUFFLE_81_ARCHITECTURE)
        self.assertEqual(config.image_size, 81)
        self.assertEqual(config.margin, 0.5)
        self.assertEqual(config.validation_interval_batches, 500)
        signature = triplet_signature(config, {"sha256": "fixture"})
        self.assertEqual(signature["architecture"], UNSHUFFLE_81_ARCHITECTURE)

    def test_vit_triplet_model_shapes(self) -> None:
        """三个分支共用 ViT 编码器，输出两组平方距离。"""
        model = TripletNetwork(128, architecture=UNSHUFFLE_81_ARCHITECTURE).eval()
        images = torch.rand(2, 1, 81, 81)
        with torch.inference_mode():
            d_ap, d_an = model(images, images, images)
            embeddings = model.encode(images)
        self.assertEqual(tuple(d_ap.shape), (2,))
        self.assertEqual(tuple(d_an.shape), (2,))
        self.assertEqual(tuple(embeddings.shape), (2, 128))


if __name__ == "__main__":
    unittest.main()
