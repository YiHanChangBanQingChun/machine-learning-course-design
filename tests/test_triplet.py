"""检查任务 3 的三元组采样、距离和训练方向。"""

from collections import Counter
import unittest

import torch

from omniglot_learning.common.batches import BatchedImageGroups
from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.common.runtime import make_loader
from omniglot_learning.task3.config import TripletTrainingConfig
from omniglot_learning.task3.data import TripletDataset, sample_triplets
from omniglot_learning.task3.model import TripletNetwork, triplet_losses


class TripletSamplingTests(unittest.TestCase):
    """检查字符关系、取样范围和增强的确定性。"""

    def setUp(self) -> None:
        """构造两个字母表及与图像索引对应的字符和书写编号。"""
        alphabets = {}
        self.identities = {}
        drawers = (1, 2, 3)
        for alphabet in ("a", "b"):
            characters = {}
            for character in ("01", "02", "03"):
                indices = {}
                for drawer in drawers:
                    index = len(self.identities)
                    indices[drawer] = index
                    self.identities[index] = (alphabet, character, drawer)
                characters[character] = indices
            alphabets[alphabet] = characters
        self.split = Split("train", alphabets, {"a": drawers, "b": drawers})

    def test_seeded_balanced_triplets_stay_within_the_split(self) -> None:
        """每个三元组使用指定划分，正、负样本关系与书写编号正确。"""
        records = sample_triplets(self.split, 21, seed=42)
        self.assertEqual(records, sample_triplets(self.split, 21, seed=42))
        alphabet_counts = Counter()
        for record in records:
            a_alphabet, a_character, a_drawer = self.identities[record.anchor_index]
            p_alphabet, p_character, p_drawer = self.identities[record.positive_index]
            n_alphabet, n_character, n_drawer = self.identities[record.negative_index]
            self.assertEqual(a_alphabet, p_alphabet)
            self.assertEqual(a_alphabet, n_alphabet)
            self.assertEqual(a_character, p_character)
            self.assertNotEqual(a_character, n_character)
            self.assertNotEqual(a_drawer, p_drawer)
            self.assertEqual(p_drawer, n_drawer)
            alphabet_counts[a_alphabet] += 1
        self.assertEqual(sorted(alphabet_counts.values()), [10, 11])

    def test_affine_copies_are_deterministic_and_only_for_training(self) -> None:
        """增强索引可以重读且输出一致，验证集请求增强时立即失败。"""
        image_count = len(self.identities)
        corpus = Corpus(torch.rand(image_count, 1, 28, 28), ())
        training = TripletDataset(corpus, self.split, 7, seed=42, affine_copies=1)
        self.assertEqual(len(training), 14)
        raw_triplet = training[0]
        record = training.triplet_records[0]
        torch.testing.assert_close(raw_triplet[0], corpus.images[record.anchor_index])
        for image, repeated in zip(training[7], training[7], strict=True):
            torch.testing.assert_close(image, repeated)
        validation = Split("validation", self.split.alphabets, self.split.drawers_by_alphabet)
        with self.assertRaises(ValueError):
            TripletDataset(corpus, validation, 7, seed=42, affine_copies=1)

    def test_batching_preserves_triplets_and_affines_after_resampling(self) -> None:
        """前后两轮都保持原取样顺序、分支关系和逐图仿射种子。"""
        rng = torch.Generator().manual_seed(42)
        images = torch.rand(len(self.identities), 1, 81, 81, generator=rng)
        corpus = Corpus(images, ())
        settings = TripletTrainingConfig(batch_size=4)
        groups = BatchedImageGroups(images, torch.device("cpu"))
        for epoch in (1, 2):
            seed = 42 + 2000 * epoch
            training = TripletDataset(corpus, self.split, 7, seed=seed, affine_copies=2)
            groups.prepare(training.image_groups(), len(training), seed)
            scalar = make_loader(training, settings, seed, shuffle=True)
            batched = groups.image_batches(settings, seed)
            for actual, expected in zip(batched, scalar, strict=True):
                for image, reference in zip(actual, expected, strict=True):
                    torch.testing.assert_close(image, reference, rtol=1e-5, atol=2e-5)


class TripletModelTests(unittest.TestCase):
    """核对三元组损失的间隔、梯度和共享网络输出。"""

    def test_loss_penalizes_only_margin_violations(self) -> None:
        """违反间隔时推远负对并拉近正对，满足间隔时两个距离均无梯度。"""
        d_ap = torch.tensor([0.25, 0.125], requires_grad=True)
        d_an = torch.tensor([0.125, 1.0], requires_grad=True)
        losses = triplet_losses(d_ap, d_an, margin=0.25)
        torch.testing.assert_close(losses, torch.tensor([0.375, 0.0]))
        loss = losses.mean()
        loss.backward()
        torch.testing.assert_close(d_ap.grad, torch.tensor([0.5, 0.0]))
        torch.testing.assert_close(d_an.grad, torch.tensor([-0.5, 0.0]))

    def test_shared_encoder_supports_both_input_layouts(self) -> None:
        """两个尺寸都用一套网络编码三类输入，距离保持平方欧氏含义。"""
        for architecture, image_size in (("spatial28", 28), ("paper105", 105)):
            with self.subTest(architecture=architecture), torch.inference_mode():
                network = TripletNetwork(embedding_dim=8, architecture=architecture)
                x_a = torch.rand(1, 1, image_size, image_size)
                x_n = torch.rand(1, 1, image_size, image_size)
                d_ap, d_an = network(x_a, x_a, x_n)
                images = torch.cat((x_a, x_a, x_n), dim=0)
                h_a, _, h_n = network.encode(images).chunk(3, dim=0)
                self.assertEqual(h_a.shape, (1, 8))
                torch.testing.assert_close(h_a.norm(dim=-1), torch.ones(1))
                torch.testing.assert_close(d_ap, torch.zeros(1))
                expected_distance = (h_a - h_n).square().sum(dim=-1)
                torch.testing.assert_close(d_an, expected_distance)


if __name__ == "__main__":
    unittest.main()
