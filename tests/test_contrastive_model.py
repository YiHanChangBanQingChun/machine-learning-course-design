"""检查对比损失的梯度、度量分支及最近邻判定。"""

from dataclasses import replace
from pathlib import Path
import unittest

import torch

from omniglot_learning.common.data import Corpus, Episode
from omniglot_learning.common.nearest_neighbor import evaluate_nearest_neighbors
from omniglot_learning.task2.config import load_contrastive_config
from omniglot_learning.task2.experiment import checkpoint_signature
from omniglot_learning.task2.model import ContrastiveSiamese, contrastive_loss


class ContrastiveModelTests(unittest.TestCase):
    """检查任务 2 使用的输入布局、配对距离和损失公式。"""

    def test_sampling_flag_changes_only_new_checkpoint_signature(self) -> None:
        """旧模式沿用已归档签名，跨编号模式单独标记以阻止误续训。"""
        root = Path(__file__).resolve().parents[1]
        base = load_contrastive_config(root / "configs/task2/course.toml", root)
        self.assertFalse(base.train_cross_drawer_negatives)
        variant = replace(base, train_cross_drawer_negatives=True)
        data = {"sha256": "test-data"}
        base_signature = checkpoint_signature(base, data)
        self.assertNotIn("train_cross_drawer_negatives", base_signature)
        expected = base_signature.copy()
        expected["train_cross_drawer_negatives"] = True
        self.assertEqual(checkpoint_signature(variant, data), expected)

    def test_contrastive_loss_gradients(self) -> None:
        """同类对靠近、间隔内异类对远离，间隔外异类对无梯度。"""
        distances = torch.tensor([0.25, 0.25, 1.25], requires_grad=True)
        labels = torch.tensor([1.0, 0.0, 0.0])
        loss = contrastive_loss(distances, labels, margin=1.0)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.625 / 3)
        expected_gradients = torch.tensor([0.5 / 3, -1.5 / 3, 0.0])
        torch.testing.assert_close(distances.grad, expected_gradients)

    def test_shared_encoder_and_input_layouts(self) -> None:
        """两个分辨率都生成归一化嵌入，同一输入的距离为零。"""
        for architecture, image_size in (("spatial28", 28), ("paper105", 105)):
            with self.subTest(architecture=architecture), torch.inference_mode():
                model = ContrastiveSiamese(embedding_dim=8, architecture=architecture)
                x_1 = torch.rand(1, 1, image_size, image_size)
                x_2 = torch.rand(1, 1, image_size, image_size)
                h_1 = model.encode(x_1)
                self.assertEqual(h_1.shape, (1, 8))
                torch.testing.assert_close(h_1.norm(dim=-1), torch.ones(1))
                torch.testing.assert_close(model(x_1, x_2), model(x_2, x_1))
                torch.testing.assert_close(model(x_1, x_1), torch.zeros(1))

    def test_identical_embeddings_have_finite_gradients(self) -> None:
        """验证向量距离在两分支输出完全相同时能够反向传播。"""
        model = ContrastiveSiamese(embedding_dim=8)
        images = torch.rand(1, 1, 28, 28)
        distances = model(images, images)
        labels = torch.zeros(1)
        loss = contrastive_loss(distances, labels, margin=1.0)
        loss.backward()
        gradients = model.backbone.feature_layer.weight.grad
        self.assertTrue(torch.isfinite(gradients).all().item())


class NearestNeighborTests(unittest.TestCase):
    """检查最近邻推断及逐查询距离的顺序。"""

    def test_distance_changes_the_prediction_and_ties_preserve_order(self) -> None:
        """不同距离可以选中不同候选，距离并列时使用候选原顺序。"""
        points = torch.tensor([[0.0, 0.0], [3.0, 0.0], [2.0, 2.0], [2.0, 2.0]])
        images = points.reshape(4, 1, 1, 2)
        corpus = Corpus(images, ("query", "a", "b", "c"))
        episode = Episode("toy", "alphabet", 13, 14, ("b",), ("a", "b", "c"), (0,), (1, 2, 3), (1,))
        results, trials = evaluate_nearest_neighbors(
            torch.nn.Flatten(start_dim=1), corpus, [episode], torch.device("cpu"), keep_trials=True,
        )
        self.assertEqual(results["euclidean"]["one_shot_accuracy"], 1.0)
        self.assertEqual(results["manhattan"]["one_shot_accuracy"], 0.0)
        self.assertEqual(trials["euclidean"][0]["prediction"], 1)
        self.assertEqual(trials["manhattan"][0]["distances"], [3.0, 4.0, 4.0])


if __name__ == "__main__":
    unittest.main()
