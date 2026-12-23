"""核对 81×81 ViT 优化入口、随机仿射增强与配置兼容性。"""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from omniglot_learning.common.data import Corpus, Split
from omniglot_learning.task4.data import ClassificationDataset
from omniglot_learning.task4.model import OmniglotClassifier
from omniglot_learning.task_t.config import AffineConfig, load_backbone_comparison_config
from omniglot_learning.task_t.model import (
    CONV_MEAN_POOL_81_ARCHITECTURE,
    KAIMING_81_ARCHITECTURE,
    STRIDE2_81_ARCHITECTURE,
    UNSHUFFLE_81_ARCHITECTURE,
    VisionTransformerBackbone,
    vit_layout,
    vit_stem_summary,
)
from omniglot_learning.task_t.training import AffineTrainingLoader, sample_affine_components


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OptimizedTokenizerTests(unittest.TestCase):
    """新入口保持 128 维特征和 1,623 类分类头，只改变图像 token 的构造。"""

    def test_new_layouts_map_81px_inputs_to_expected_tokens(self) -> None:
        """三组入口分别输出 49、49 和 121 个图像 token，参数量与位置嵌入一致。"""
        cases = (
            (KAIMING_81_ARCHITECTURE, 7, 1051287),
            (UNSHUFFLE_81_ARCHITECTURE, 7, 1104215),
            (STRIDE2_81_ARCHITECTURE, 11, 1111127),
        )
        images = torch.randn(2, 1, 81, 81)
        for architecture, grid_side, expected_parameters in cases:
            with self.subTest(architecture=architecture):
                self.assertEqual(vit_layout(architecture), (4, 2, grid_side))
                backbone = VisionTransformerBackbone(architecture).eval()
                model = OmniglotClassifier(num_classes=1623, backbone=backbone).eval()
                self.assertEqual(
                    backbone.position_embedding.shape, (1, grid_side * grid_side + 1, 128),
                )
                with torch.no_grad():
                    self.assertEqual(model(images).shape, (2, 1623))
                self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), expected_parameters)
                with self.assertRaises(ValueError):
                    model(torch.randn(2, 1, 28, 28))

    def test_unshuffle_keeps_every_input_pixel(self) -> None:
        """像素重排把每个 3×3 块放入通道维，第一层卷积读取 9 个通道。"""
        backbone = VisionTransformerBackbone(UNSHUFFLE_81_ARCHITECTURE)
        first_conv = backbone.patch_projection[0]
        self.assertIsInstance(first_conv, nn.Conv2d)
        self.assertEqual(first_conv.in_channels, 9)
        self.assertEqual(backbone.unshuffle_factor, 3)
        rearranged = torch.nn.functional.pixel_unshuffle(torch.arange(81.0 * 81).reshape(1, 1, 81, 81), 3)
        self.assertEqual(rearranged.numel(), 81 * 81)
        self.assertEqual(rearranged.shape[-2:], (27, 27))

    def test_kaiming_stem_increases_initial_token_scale(self) -> None:
        """同一随机输入下，优化入口的 token 尺度明显高于历史 xavier 入口。"""
        images = torch.randn(4, 1, 81, 81)
        scales = []
        for architecture in (CONV_MEAN_POOL_81_ARCHITECTURE, KAIMING_81_ARCHITECTURE):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                backbone = VisionTransformerBackbone(architecture).eval()
                recorded = []
                handle = backbone.patch_projection.register_forward_hook(
                    lambda module, inputs, output: recorded.append(output.detach())
                )
                with torch.no_grad():
                    backbone.forward_features(images)
                handle.remove()
            tokens = recorded[0].flatten(2).transpose(1, 2)
            scales.append(float(tokens.std()))
        self.assertGreater(scales[1], 5 * scales[0])

    def test_gradients_reach_the_optimized_stem(self) -> None:
        """分类特征的梯度能回到第一层卷积，说明新入口参与端到端训练。"""
        for architecture in (UNSHUFFLE_81_ARCHITECTURE, STRIDE2_81_ARCHITECTURE):
            with self.subTest(architecture=architecture):
                backbone = VisionTransformerBackbone(architecture)
                features = backbone.forward_features(torch.randn(2, 1, 81, 81))
                features[:, 0].sum().backward()
                gradient = backbone.patch_projection[0].weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_stem_summary_reports_grids(self) -> None:
        """结构图描述包含重排、步长串、逐级特征图边长和 Kaiming 初始化。"""
        self.assertIn("3×3 unshuffle", vit_stem_summary(UNSHUFFLE_81_ARCHITECTURE))
        self.assertIn("27 → 14 → 7", vit_stem_summary(UNSHUFFLE_81_ARCHITECTURE))
        self.assertIn("Kaiming init", vit_stem_summary(UNSHUFFLE_81_ARCHITECTURE))
        self.assertIn("Strides 2, 2, 2", vit_stem_summary(STRIDE2_81_ARCHITECTURE))
        self.assertIn("41 → 21 → 11", vit_stem_summary(STRIDE2_81_ARCHITECTURE))
        self.assertIn("Kaiming init", vit_stem_summary(STRIDE2_81_ARCHITECTURE))
        self.assertNotIn("Kaiming init", vit_stem_summary(CONV_MEAN_POOL_81_ARCHITECTURE))
        with self.assertRaises(ValueError):
            vit_stem_summary("vit28_conv_mean_pool")


class AffineConfigTests(unittest.TestCase):
    """仿射配置只在显式启用时进入归档，旧配置的快照保持不变。"""

    def test_old_configs_do_not_record_affine(self) -> None:
        """未启用仿射的旧 TOML 快照没有 affine 字段，历史检查点签名不受影响。"""
        for name in ("transformer.toml", "transformer81_conv_mean_pool.toml"):
            with self.subTest(config=name):
                config = load_backbone_comparison_config(PROJECT_ROOT / "configs/task-t" / name, PROJECT_ROOT)
                self.assertNotIn("affine", config.snapshot())
                self.assertIsNone(config.affine)

    def test_affine_recipe_only_adds_its_own_table(self) -> None:
        """命名方案叠加到干净基线，运行目录和检查点签名记录 affine。"""
        baseline = load_backbone_comparison_config(
            PROJECT_ROOT / "configs/task-t/transformer_conv_mean_pool.toml", PROJECT_ROOT,
        )
        candidate = load_backbone_comparison_config(
            PROJECT_ROOT / "configs/task-t/transformer_conv_mean_pool.toml", PROJECT_ROOT, recipe="affine",
        )
        self.assertEqual(set(candidate.recipe_settings()), {"affine"})
        self.assertEqual(candidate.run_dir.name, f"{baseline.run_dir.name}-affine")
        snapshot = candidate.snapshot()
        self.assertEqual(snapshot["affine"], candidate.recipe_settings()["affine"])
        self.assertEqual(baseline.recipe_settings(), {})
        with self.assertRaises(ValueError):
            load_backbone_comparison_config(
                PROJECT_ROOT / "configs/task-t/transformer81_conv_mean_pool.toml", PROJECT_ROOT, recipe="affine",
            )

    def test_invalid_affine_ranges_raise(self) -> None:
        """缩放下界高于上界、旋转超出 180 度或概率越界都会被拒绝。"""
        invalid = (
            {"min_scale": 1.5, "max_scale": 1.2},
            {"max_rotation_degrees": 180.0},
            {"component_probability": 1.5},
            {"max_translation_fraction": 0.6},
        )
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    AffineConfig(**values).validate()

    def test_embedded_affine_table_is_parsed(self) -> None:
        """TOML 中的 [affine] 表直接启用仿射，和命名方案记录相同的字段。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "affine.toml"
            path.write_text(
                "data_dir = \"data\"\n"
                "run_dir = \"runs/tmp\"\n"
                "seed = 42\n"
                "device = \"cpu\"\n"
                "threads = 2\n"
                "architecture = \"vit81_unshuffle_conv_mean_pool\"\n"
                "embedding_dim = 128\n"
                "protocol = \"closed-set\"\n"
                "[training]\n"
                "max_epochs = 20\n"
                "[affine]\n"
                "max_rotation_degrees = 5.0\n",
                encoding="utf-8",
            )
            config = load_backbone_comparison_config(path, PROJECT_ROOT)
            self.assertEqual(config.affine.max_rotation_degrees, 5.0)
            self.assertEqual(config.image_size, 81)
            self.assertIn("affine", config.snapshot())


class AffineConfigBoundsTests(unittest.TestCase):
    """平移范围按布局边长校验，缺少架构时给出可读的方案错误。"""

    def _write(self, directory: str, name: str, text: str) -> Path:
        """把临时 TOML 写入测试目录并返回路径。"""
        path = Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_translation_range_is_validated_at_config_load(self) -> None:
        """81×81 输入允许最多 39 像素平移，40 像素在读取配置时即被拒绝。"""
        base = (PROJECT_ROOT / "configs/task-t/transformer81_unshuffle.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            valid_text = base.replace("max_translation_pixels = 3", "max_translation_pixels = 39")
            valid = self._write(directory, "valid.toml", valid_text)
            self.assertEqual(
                load_backbone_comparison_config(valid, PROJECT_ROOT).augmentation.max_translation_pixels, 39,
            )
            invalid_text = base.replace("max_translation_pixels = 3", "max_translation_pixels = 40")
            invalid = self._write(directory, "invalid.toml", invalid_text)
            with self.assertRaises(ValueError):
                load_backbone_comparison_config(invalid, PROJECT_ROOT)

    def test_translation_without_architecture_reports_scheme_error(self) -> None:
        """省略 architecture 时按「方案只用于 ViT」报 ValueError，而不是 KeyError。"""
        text = (
            'data_dir = "data"\n'
            'run_dir = "runs/tmp"\n'
            "seed = 42\n"
            'device = "cpu"\n'
            "threads = 2\n"
            "embedding_dim = 128\n"
            'protocol = "closed-set"\n'
            "[training]\n"
            "max_epochs = 20\n"
            "[augmentation]\n"
            "max_translation_pixels = 1\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, "no_architecture.toml", text)
            with self.assertRaises(ValueError):
                load_backbone_comparison_config(path, PROJECT_ROOT)


class AffineLoaderTests(unittest.TestCase):
    """逐轮仿射在训练设备上按批变形，标签与样本顺序保持一致。"""

    def _corpus(self) -> Corpus:
        """构造两类常数图，便于从变形结果的中心像素核对标签。"""
        pixels = torch.empty(8, 1, 28, 28)
        pixels[:4] = 0.25
        pixels[4:] = 0.75
        paths = tuple(f"example-{index}.png" for index in range(8))
        corpus = Corpus(pixels, paths)
        return corpus

    def _alphabets(self) -> dict:
        """按字母表、字符和书写编号登记两类各四张训练图。"""
        alphabets = {
            "Alphabet": {
                "character01": {1: 0, 2: 1, 3: 2, 4: 3},
                "character02": {1: 4, 2: 5, 3: 6, 4: 7},
            },
        }
        return alphabets

    def _dataset(self) -> ClassificationDataset:
        """返回训练划分的两类数据集。"""
        split = Split("train", self._alphabets(), {"Alphabet": (1, 2, 3, 4)})
        dataset = ClassificationDataset(
            self._corpus(), split, ("Alphabet/character01", "Alphabet/character02"),
        )
        return dataset

    def _settings(self, batch_size: int = 4) -> object:
        """返回仅提供批大小的最小训练设置对象。"""
        class Settings:
            pass
        settings = Settings()
        settings.batch_size = batch_size
        return settings

    def _collect(self, loader: AffineTrainingLoader) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """遍历一轮，返回各批图像和标签。"""
        images = []
        labels = []
        for batch_images, batch_labels in loader:
            images.append(batch_images)
            labels.append(batch_labels)
        return images, labels

    def test_seeded_batches_are_reproducible_and_change_between_epochs(self) -> None:
        """相同种子得到相同的变形图像，换种子后同一批图像不同。"""
        dataset = self._dataset()
        affine = AffineConfig(min_scale=0.8, max_scale=1.2, max_translation_fraction=0.0)
        first = AffineTrainingLoader(dataset, torch.device("cpu"), self._settings(), 11, affine)
        repeated = AffineTrainingLoader(dataset, torch.device("cpu"), self._settings(), 11, affine)
        other = AffineTrainingLoader(dataset, torch.device("cpu"), self._settings(), 12, affine)
        first_images, first_labels = self._collect(first)
        repeated_images, _ = self._collect(repeated)
        other_images, _ = self._collect(other)
        self.assertEqual(len(first_images), 2)
        for left, right in zip(first_images, repeated_images, strict=True):
            torch.testing.assert_close(left, right)
        self.assertFalse(torch.allclose(first_images[0], other_images[0]))
        self.assertEqual(torch.cat(first_labels).sort().values.tolist(), [0, 0, 0, 0, 1, 1, 1, 1])

    def test_labels_follow_the_warped_images(self) -> None:
        """中心像素保留类别常数，逐批核对标签与图像类别一致。"""
        dataset = self._dataset()
        affine = AffineConfig(
            max_rotation_degrees=0.0, max_shear=0.0, min_scale=0.8, max_scale=0.8,
            max_translation_fraction=0.0, component_probability=1.0,
        )
        loader = AffineTrainingLoader(dataset, torch.device("cpu"), self._settings(), 3, affine)
        images, labels = self._collect(loader)
        for batch_images, batch_labels in zip(images, labels, strict=True):
            centers = batch_images[:, 0, 14, 14]
            expected = torch.where(batch_labels == 0, torch.tensor(0.25), torch.tensor(0.75))
            torch.testing.assert_close(centers, expected)

    def test_translation_offsets_keep_images_and_labels_aligned(self) -> None:
        """仿射之后再叠加整像素平移，不影响批次大小与标签。"""
        dataset = self._dataset()
        affine = AffineConfig(component_probability=0.0)
        loader = AffineTrainingLoader(
            dataset, torch.device("cpu"), self._settings(batch_size=8), 5, affine, translation_pixels=2,
        )
        self.assertEqual(len(loader), 1)
        images, labels = self._collect(loader)
        self.assertEqual(images[0].shape, (8, 1, 28, 28))
        self.assertEqual(labels[0].sort().values.tolist(), [0, 0, 0, 0, 1, 1, 1, 1])
        # 概率为 0 时仿射是恒等变换，仅剩平移；四边像素至少有一处被清零。
        self.assertTrue(torch.any(images[0] == 0.0))

    def test_shuffle_seed_is_independent_from_affine_seed(self) -> None:
        """批次顺序只由 shuffle_seed 决定，仿射采样种子不影响图像顺序。"""
        dataset = self._dataset()
        first = AffineTrainingLoader(
            dataset, torch.device("cpu"), self._settings(batch_size=8), 5, AffineConfig(), shuffle_seed=7,
        )
        second = AffineTrainingLoader(
            dataset, torch.device("cpu"), self._settings(batch_size=8), 6, AffineConfig(), shuffle_seed=7,
        )
        _, first_labels = self._collect(first)
        _, second_labels = self._collect(second)
        generator = torch.Generator()
        generator.manual_seed(7)
        order = torch.randperm(8, generator=generator)
        base_labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(first_labels[0].tolist(), base_labels[order].tolist())
        self.assertEqual(first_labels[0].tolist(), second_labels[0].tolist())

    def test_loader_rejects_validation_split_and_bad_translation(self) -> None:
        """增强只允许训练集，且平移上限需要小于图边长的一半。"""
        dataset = self._dataset()
        validation = ClassificationDataset(
            dataset.corpus,
            Split("validation", self._alphabets(), {"Alphabet": (1, 2, 3, 4)}),
            ("Alphabet/character01", "Alphabet/character02"),
        )
        with self.assertRaises(ValueError):
            AffineTrainingLoader(validation, torch.device("cpu"), self._settings(), 1, AffineConfig())
        with self.assertRaises(ValueError):
            AffineTrainingLoader(
                dataset, torch.device("cpu"), self._settings(), 1, AffineConfig(), translation_pixels=14,
            )


class AffineSamplesTests(unittest.TestCase):
    """批量采样与 shared 逆矩阵工具可以直接衔接。"""

    def test_component_count_and_ranges(self) -> None:
        """采样结果形状为 8 列，且全启用时落在配置区间内。"""
        settings = AffineConfig(
            max_rotation_degrees=0.0, max_shear=0.0, min_scale=1.0, max_scale=1.0,
            max_translation_fraction=0.0, component_probability=1.0,
        )
        components = sample_affine_components(5, 42, settings, 81)
        self.assertEqual(components.shape, (5, 8))
        self.assertTrue(torch.allclose(components[:, 0], torch.ones(5)))
        self.assertTrue(torch.allclose(components[:, 1], torch.zeros(5)))
        scattered = sample_affine_components(200, 7, AffineConfig(), 81)
        self.assertGreater(float(scattered[:, 2].min()), 0.0)
        self.assertLessEqual(float(scattered[:, 2].max()), 1.2)


if __name__ == "__main__":
    unittest.main()
