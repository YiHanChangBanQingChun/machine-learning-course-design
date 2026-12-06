"""验证任务 4 的类别映射、闭集划分与普通分类网络。"""

from pathlib import Path
import random
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from omniglot_learning.common.augmentation import distort_image
from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.common.runtime import make_loader
from omniglot_learning.task4.config import ClassificationTrainingConfig
from omniglot_learning.task4.data import (
    BatchedClassificationImages, ClassificationDataset, build_class_names, load_classification_data,
)
from omniglot_learning.task4.model import OmniglotClassifier


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
OMNIGLOT_ROOT = DATA_ROOT / "omniglot-py"


class ClassificationDataTests(unittest.TestCase):
    def test_one_shot_uses_shared_course_split(self) -> None:
        """方式 1 直接沿用前三个任务的划分和图像顺序。"""
        with patch("omniglot_learning.task4.data.load_data") as load_data:
            expected = (object(), object(), object(), object())
            load_data.return_value = expected
            actual = load_classification_data(DATA_ROOT, 28, "one-shot")
        load_data.assert_called_once_with(DATA_ROOT, 28)
        self.assertEqual(actual, expected)

    def test_class_identity_includes_alphabet(self) -> None:
        """同名字符目录按所属字母表区分，标签位置以训练类别顺序为准。"""
        images = torch.zeros(2, 1, 28, 28)
        corpus = Corpus(images, ("B/character01/01.png", "A/character01/01.png"))
        split = Split(
            "train",
            {"B": {"character01": {1: 0}}, "A": {"character01": {1: 1}}},
            {"A": (1,), "B": (1,)},
        )
        class_names = build_class_names(split)
        self.assertEqual(class_names, ("A/character01", "B/character01"))
        dataset = ClassificationDataset(corpus, split, class_names)
        self.assertEqual(dataset.image_indices, (1, 0))
        self.assertEqual(dataset[0][1], 0)
        self.assertEqual(dataset[1][1], 1)
        with self.assertRaisesRegex(ValueError, "分类头未包含"):
            ClassificationDataset(corpus, split, ("A/character01",))

    def test_affine_copies_keep_original_images_and_labels(self) -> None:
        """两张训练图增为十八张，增强副本仍配原始标签，验证集无法启用。"""
        rng = torch.Generator().manual_seed(42)
        corpus = Corpus(torch.rand(2, 1, 81, 81, generator=rng), ())
        alphabets = {"A": {"01": {1: 0}, "02": {1: 1}}}
        drawers = {"A": (1,)}
        split = Split("train", alphabets, drawers)
        class_names = build_class_names(split)
        training = ClassificationDataset(corpus, split, class_names)
        cpu = torch.device("cpu")
        settings = ClassificationTrainingConfig(batch_size=4)
        batcher = BatchedClassificationImages(training, cpu, seed=42, affine_copies=8)
        expected_indices = make_loader(range(18), settings, 43, shuffle=True)
        for (images, labels), indices in zip(batcher.batches(settings, 43), expected_indices, strict=True):
            for image, label, index in zip(images, labels, indices.tolist(), strict=True):
                expected_image, expected_label = training[index % len(training)]
                if index >= len(training):
                    expected_image = distort_image(expected_image, random.Random(42 + index))
                self.assertEqual(label.item(), expected_label)
                torch.testing.assert_close(image, expected_image, rtol=1e-5, atol=2e-5)
        validation = ClassificationDataset(corpus, Split("validation", alphabets, drawers), class_names)
        with self.assertRaisesRegex(ValueError, "只用于分类训练集"):
            BatchedClassificationImages(validation, cpu, seed=42, affine_copies=8)

    @unittest.skipUnless(
        (OMNIGLOT_ROOT / "images_background").is_dir() and (OMNIGLOT_ROOT / "images_evaluation").is_dir(),
        "本地 Omniglot 未完整解压",
    )
    def test_closed_set_uses_all_images_and_the_same_class_ids(self) -> None:
        """三个划分共享 1623 类，且每个字符的 20 张图均恰好使用一次。"""
        corpus, train, validation, test = load_classification_data(DATA_ROOT, 28, "closed-set")
        class_names = build_class_names(train)
        self.assertEqual(len(class_names), 1623)
        self.assertEqual(corpus.images.shape, (32460, 1, 28, 28))
        self.assertEqual(len(set(corpus.relative_paths)), 32460)

        all_indices = set()
        expected_drawers = (tuple(range(1, 13)), tuple(range(13, 17)), tuple(range(17, 21)))
        for split, drawers in zip((train, validation, test), expected_drawers, strict=True):
            self.assertEqual(len(split.alphabets), 50)
            self.assertEqual(build_class_names(split), class_names)
            self.assertEqual(set(split.drawers_by_alphabet.values()), {drawers})
            dataset = ClassificationDataset(corpus, split, class_names)
            self.assertEqual(len(dataset), len(class_names) * len(drawers))
            current_indices = set(dataset.image_indices)
            self.assertFalse(all_indices & current_indices)
            all_indices.update(current_indices)
            for class_id, class_name in enumerate(class_names):
                position = class_id * len(drawers)
                self.assertEqual(dataset[position][1], class_id)
                image_index = dataset.image_indices[position]
                # 相对路径首段是图像包名称，其后是字母表和字符目录。
                parts = Path(corpus.relative_paths[image_index]).parts
                self.assertEqual("/".join(parts[1:3]), class_name)
                alphabet, character = class_name.split("/")
                slots = split.alphabets[alphabet][character]
                self.assertEqual(tuple(slots), drawers)
        self.assertEqual(all_indices, set(range(32460)))


class ClassifierTests(unittest.TestCase):
    def test_input_layouts_expose_logits_and_normalized_features(self) -> None:
        """28×28 和 105×105 的分类头均接收相同维度的 CNN 特征。"""
        for architecture, size in (("spatial28", 28), ("paper105", 105)):
            with self.subTest(architecture=architecture), torch.no_grad():
                model = OmniglotClassifier(3, embedding_dim=8, architecture=architecture)
                model.backbone.feature_layer.weight.zero_()
                model.backbone.feature_layer.bias.fill_(1.0)
                images = torch.zeros(2, 1, size, size)
                features = model.forward_features(images)
                logits = model(images)
                embeddings = model.encode(images)
                self.assertEqual(logits.shape, (2, 3))
                self.assertEqual(embeddings.shape, (2, 8))
                self.assertEqual(embeddings.dtype, torch.float32)
                torch.testing.assert_close(embeddings.norm(dim=-1), torch.ones(2))
                torch.testing.assert_close(logits, model.classifier(features))

    def test_cross_entropy_updates_feature_and_classifier_gradients(self) -> None:
        """分类损失可以将梯度传回 CNN 特征层。"""
        model = OmniglotClassifier(3, embedding_dim=8)
        with torch.no_grad():
            model.backbone.feature_layer.bias.fill_(1.0)
        images = torch.ones(2, 1, 28, 28)
        targets = torch.tensor([0, 1])
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(model.backbone.feature_layer.bias.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.classifier.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
