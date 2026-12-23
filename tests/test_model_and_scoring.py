"""验证孪生网络、优化器、实验组合及成对分类阈值。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from omniglot_learning.common.config import TrainingConfig
from omniglot_learning.common.runtime import set_schedule
from omniglot_learning.task1.config import Config, LayerConfig, load_config, select_paper_variant
from omniglot_learning.task1.evaluation import select_threshold, verification_accuracy
from omniglot_learning.task1.experiment import Experiment, build_optimizer, checkpoint_signature
from omniglot_learning.task1.model import KochSiamese


class KochSiameseTests(unittest.TestCase):
    """验证课程版与论文版的网络行为、训练参数和评分结果。"""

    def test_symmetric_logits_and_probability(self) -> None:
        """检查原始评分等于无偏置的加权绝对差，且交换两张图时评分相同。"""
        torch.manual_seed(42)
        model = KochSiamese().eval()
        x_1 = torch.rand(2, 1, 28, 28)
        x_2 = torch.rand(2, 1, 28, 28)
        with torch.inference_mode():
            h_1 = model.backbone(x_1)
            h_2 = model.backbone(x_2)
            logits = model(x_1, x_2)
            swapped_logits = model(x_2, x_1)
            alpha = model.similarity_layer.weight.squeeze(0)
            expected_logits = ((h_1 - h_2).abs() * alpha).sum(dim=-1)
            probabilities = torch.sigmoid(logits)
        self.assertEqual(h_1.shape, (2, 4096))
        self.assertEqual(logits.shape, (2,))
        self.assertIsNone(model.similarity_layer.bias)
        torch.testing.assert_close(logits, swapped_logits)
        torch.testing.assert_close(logits, expected_logits, atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.all((probabilities > 0) & (probabilities < 1)).item())

    def test_spatial28_retains_spatial_features(self) -> None:
        """检查课程版全连接层接收 3×3 特征图，并对相同输入给出零 logit。"""
        model = KochSiamese("spatial28").eval()
        images = torch.rand(2, 1, 28, 28)
        with torch.inference_mode():
            features = model.backbone(images)
            logits = model(images, images)
        self.assertEqual(model.backbone.feature_layer.in_features, 256 * 3 * 3)
        self.assertEqual(features.shape, (2, 4096))
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))

    def test_paper_layouts_match_figure_four_geometry(self) -> None:
        """核对相同的有效卷积和池化在 81 与 105 两种输入下得到的尺寸。"""
        layouts = (
            ("paper81", 81, (72, 36, 30, 15, 12, 6, 3)),
            ("paper105", 105, (96, 48, 42, 21, 18, 9, 6)),
        )
        for architecture, image_size, stage_sizes in layouts:
            with self.subTest(architecture=architecture):
                model = KochSiamese(architecture).eval()
                backbone = model.backbone
                convolution_layers = (backbone.conv1, backbone.conv2, backbone.conv3, backbone.conv4)
                images = torch.zeros(1, 1, image_size, image_size)
                features = images
                observed = []
                with torch.inference_mode():
                    for index, layer in enumerate(convolution_layers):
                        features = backbone.relu(layer(features))
                        observed.append(tuple(features.shape[-2:]))
                        if index < 3:
                            features = backbone.pool(features)
                            observed.append(tuple(features.shape[-2:]))
                    embeddings = backbone(images)
                expected = [(size, size) for size in stage_sizes]
                self.assertEqual(observed, expected)
                output_size = stage_sizes[-1]
                self.assertEqual(backbone.feature_layer.in_features, 256 * output_size * output_size)
                self.assertEqual(embeddings.shape, (1, 4096))

    def test_course32_uses_four_by_four_feature_map(self) -> None:
        """32×32 对照保持卷积通道和特征维数，最后一个空间网格为 4×4。"""
        project_root = Path(__file__).resolve().parents[1]
        config = load_config(Path("configs/task1/course32.toml"), project_root)
        self.assertEqual(config.image_size, 32)
        self.assertTrue(config.batched_pairs)
        model = KochSiamese(config.architecture).eval()
        images = torch.zeros(1, 1, 32, 32)
        with torch.inference_mode():
            embeddings = model.backbone(images)
        self.assertEqual(model.backbone.feature_layer.in_features, 256 * 4 * 4)
        self.assertEqual(embeddings.shape, (1, 4096))

    def test_training_ablation_changes_only_pair_sampling_signature(self) -> None:
        """独立训练抽样保留新协议及其验证、测试设置，检查点记录这一变化。"""
        config = Config(Path("."), Path("."), 42, "cpu", 2, TrainingConfig(), architecture="spatial28")
        description = {"sha256": "fixture"}
        expected = checkpoint_signature(config, description)
        expected["independent_train_pairs"] = True
        independent_config = replace(config, independent_train_pairs=True)
        self.assertEqual(checkpoint_signature(independent_config, description), expected)

    def test_variants_preserve_input_sizes_and_have_independent_paths(self) -> None:
        """核对六种组合的配对预算、输入边长和运行目录。"""
        project_root = Path(__file__).resolve().parents[1]
        course = load_config(project_root / "configs/task1/course.toml", project_root)
        paper = load_config(project_root / "configs/task1/paper.toml", project_root)
        paper81 = load_config(project_root / "configs/task1/paper81.toml", project_root)
        self.assertEqual(course.image_size, 28)
        self.assertEqual(paper.image_size, 105)
        self.assertEqual(paper81.image_size, 81)
        self.assertEqual(paper81.training.train_pairs, 150000)
        self.assertEqual(paper81.training.affine_copies, 0)
        self.assertEqual(paper81.training, select_paper_variant(paper, "150k").training)
        variants = {
            "30k": (30000, 0), "30k-affine": (30000, 8),
            "90k": (90000, 0), "90k-affine": (90000, 8),
            "150k": (150000, 0), "150k-affine": (150000, 8),
        }
        for name, (pair_count, affine_copies) in variants.items():
            with self.subTest(name=name):
                paper_config = select_paper_variant(paper, name)
                course_config = select_paper_variant(course, name)
                paper81_config = select_paper_variant(paper81, name)
                course_run_name = "task1_course"
                if name != "30k":
                    course_run_name = f"task1_course_{name}"
                self.assertEqual(paper_config.run_dir, project_root / "runs" / "task1_paper" / name)
                self.assertEqual(course_config.run_dir, project_root / "runs" / course_run_name)
                self.assertEqual(paper81_config.run_dir, project_root / "runs" / "task1_paper81" / name)
                self.assertEqual(paper_config.image_size, 105)
                self.assertEqual(course_config.image_size, 28)
                self.assertEqual(course_config.architecture, "spatial28")
                self.assertEqual(paper81_config.image_size, 81)
                for config in (paper_config, course_config, paper81_config):
                    self.assertEqual(config.training.train_pairs, pair_count)
                    self.assertEqual(config.training.affine_copies, affine_copies)
                    self.assertEqual(config.training.batch_size, 128)
                if name == "30k":
                    self.assertEqual(course_config, course)
                    self.assertEqual(paper_config, paper)
                if name == "150k":
                    self.assertEqual(paper81_config, paper81)

    def test_feature_l2_followup_preserves_the_90k_affine_baseline(self) -> None:
        """核对新配置仅改变特征层的权重 L2，使用独立的运行目录。"""
        project_root = Path(__file__).resolve().parents[1]
        profile = load_config(project_root / "configs/task1/course32.toml", project_root)
        baseline = select_paper_variant(profile, "90k-affine")
        config_path = project_root / "configs/task1/experiments/course32_90k_affine_feature_l2.toml"
        followup = load_config(config_path, project_root)
        expected_layers = {"feature_layer": LayerConfig(l2_penalty=0.0002)}
        unchanged_settings = replace(followup, layers={}, run_dir=baseline.run_dir)
        self.assertEqual(followup.layers, expected_layers)
        self.assertEqual(unchanged_settings, baseline)
        self.assertNotEqual(followup.run_dir, baseline.run_dir)

    def test_refinement_configs_preserve_the_150k_affine_baseline(self) -> None:
        """仿射顺序与逐层学习率分别出现在独立配置，续训签名也能区分顺序。"""
        project_root = Path(__file__).resolve().parents[1]
        profile = load_config(project_root / "configs/task1/course.toml", project_root)
        # Win11 基线由批跑入口启用批量配对。
        profile = replace(profile, batched_pairs=True)
        baseline = select_paper_variant(profile, "150k-affine")
        directory = project_root / "configs/task1/experiments"
        affine_order = load_config(directory / "course_150k_affine_before_resize.toml", project_root)
        feature_lr = load_config(directory / "course_150k_affine_feature_lr.toml", project_root)
        self.assertNotEqual(affine_order.run_dir, baseline.run_dir)
        self.assertNotEqual(feature_lr.run_dir, baseline.run_dir)
        self.assertEqual(replace(affine_order, affine_before_resize=False, run_dir=baseline.run_dir), baseline)
        self.assertEqual(replace(feature_lr, layers={}, run_dir=baseline.run_dir), baseline)
        self.assertEqual(feature_lr.layers, {"feature_layer": LayerConfig(learning_rate=0.005)})

        description = {"sha256": "resized", "affine_source_sha256": "original"}
        signature = checkpoint_signature(baseline, description)
        self.assertNotIn("affine_source_sha256", signature)
        signature["affine_before_resize"] = True
        signature["affine_source_sha256"] = "original"
        self.assertEqual(checkpoint_signature(affine_order, description), signature)

    def test_layerwise_learning_rate_momentum_and_l2(self) -> None:
        """核对逐层学习率、动量和 L2 系数对优化器的影响。"""
        model = KochSiamese()
        layers = {
            "similarity_layer": LayerConfig(learning_rate=0.003, maximum_momentum=0.7, l2_penalty=0.001),
        }
        settings = TrainingConfig()
        config = Config(Path("."), Path("."), 42, "cpu", 2, settings, layers=layers)
        optimizer = build_optimizer(model, config)
        set_schedule(optimizer, settings, 21)
        for group in optimizer.param_groups:
            parameter = group["params"][0]
            if parameter is model.similarity_layer.weight:
                self.assertAlmostEqual(group["lr"], 0.003 * 0.99 ** 20)
                self.assertAlmostEqual(group["momentum"], 0.7)
                self.assertAlmostEqual(group["weight_decay"], 0.002)
            elif parameter is model.backbone.conv1.bias:
                self.assertEqual(group["weight_decay"], 0.0)

    def test_course_uses_layer_groups_and_update_velocity(self) -> None:
        """核对课程版的权重衰减和论文动量，以及旧课程归档的优化器结构。"""
        model = KochSiamese("spatial28")
        settings = TrainingConfig()
        config = Config(Path("."), Path("."), 42, "cpu", 2, settings, architecture="spatial28")
        optimizer = build_optimizer(model, config)
        self.assertEqual(len(optimizer.param_groups), 11)
        for group in optimizer.param_groups:
            self.assertTrue(group["paper_velocity"])
            parameter = group["params"][0]
            expected_decay = 0.0
            if parameter.ndim > 1:
                expected_decay = settings.weight_decay
            self.assertEqual(group["weight_decay"], expected_decay)
        legacy = build_optimizer(model, replace(config, legacy_protocol=True))
        self.assertEqual(len(legacy.param_groups), 1)
        self.assertNotIn("paper_velocity", legacy.param_groups[0])

    def test_new_config_opens_matching_legacy_checkpoint(self) -> None:
        """使用当前入口读取旧协议签名，仍拒绝错误的种子或不同的数据指纹。"""
        with TemporaryDirectory() as directory:
            config = Config(Path("."), Path(directory), 42, "cpu", 2, TrainingConfig())
            experiment = Experiment(config)
            description = {"sha256": "fixture"}
            signature = checkpoint_signature(config, description)
            legacy_config = replace(config, legacy_protocol=True)
            legacy_signature = checkpoint_signature(legacy_config, description)
            torch.save({"signature": legacy_signature}, experiment.checkpoint_path)
            self.assertNotEqual(signature, legacy_signature)
            self.assertEqual(experiment._read_checkpoint(signature)["signature"], legacy_signature)
            wrong_seed = checkpoint_signature(replace(config, seed=43), description)
            wrong_data = checkpoint_signature(config, {"sha256": "different"})
            for mismatched in (wrong_seed, wrong_data):
                with self.assertRaisesRegex(ValueError, "检查点不一致"):
                    experiment._read_checkpoint(mismatched)

    def test_paper_momentum_carries_previous_update_after_decay(self) -> None:
        """核对跨轮衰减时的论文动量公式、断点恢复和旧优化器行为。"""
        settings = TrainingConfig(
            learning_rate=0.1, learning_rate_decay=0.5, initial_momentum=0.5,
            maximum_momentum=0.5, weight_decay=0.0,
        )
        for paper_velocity in (True, False):
            with self.subTest(paper_velocity=paper_velocity):
                parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
                optimizer = torch.optim.SGD([parameter], lr=0.1, momentum=0.5)
                if paper_velocity:
                    optimizer.param_groups[0]["paper_velocity"] = True
                set_schedule(optimizer, settings, epoch=1)
                parameter.grad = torch.full_like(parameter, 0.4)
                optimizer.step()
                self.assertAlmostEqual(parameter.item(), 0.96)

                resumed_parameter = torch.nn.Parameter(parameter.detach().clone())
                resumed = torch.optim.SGD([resumed_parameter], lr=0.1, momentum=0.5)
                resumed.param_groups[0]["paper_velocity"] = True
                resumed.load_state_dict(optimizer.state_dict())
                set_schedule(resumed, settings, epoch=2)
                resumed_parameter.grad = torch.full_like(resumed_parameter, 0.2)
                resumed.step()
                if paper_velocity:
                    expected = 0.93
                else:
                    expected = 0.94
                self.assertAlmostEqual(resumed_parameter.item(), expected)

    def test_threshold_respects_ties_and_endpoints(self) -> None:
        """验证阈值的并列选择规则及全部预测为异类时的边界情况。"""
        probabilities = torch.tensor([0.1, 0.3, 0.3, 0.7, 1.0])
        labels = torch.tensor([0, 0, 1, 1, 1])
        threshold = select_threshold(probabilities, labels)
        accuracy = verification_accuracy(probabilities, labels, threshold)
        self.assertEqual(threshold, 0.5)
        self.assertEqual(accuracy, 0.8)

        labels = torch.zeros_like(labels)
        threshold = select_threshold(probabilities, labels)
        self.assertGreater(threshold, 1.0)
        self.assertEqual(verification_accuracy(probabilities, labels, threshold), 1.0)


if __name__ == "__main__":
    unittest.main()
